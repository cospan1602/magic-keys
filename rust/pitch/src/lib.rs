//! pYIN pitch tracking for Magic Keys, compiled to WebAssembly.
//!
//! This is a port of `src/listen/pitch.ts`. The one real change is how the YIN
//! difference function is computed. The direct sum
//!
//! ```text
//! d(τ) = Σ_{j<w} (x[j] − x[j+τ])²
//! ```
//!
//! costs O(w · maxLag) per frame. Expanding the square gives
//!
//! ```text
//! d(τ) = e(0) + e(τ) − 2·r(τ)
//! ```
//!
//! where e(τ) = Σ_{j<w} x[j+τ]² is a sliding energy (a prefix sum) and
//! r(τ) = Σ_{j<w} x[j]·x[j+τ] is a cross-correlation, which an FFT gives for
//! every τ at once in O(N log N). On a 2048-sample mic frame at 48 kHz that is
//! the difference between ~750k multiply-adds and a couple of 4096-point FFTs.

use realfft::num_complex::Complex;
use realfft::{RealFftPlanner, RealToComplex, ComplexToReal};
use std::sync::Arc;
use wasm_bindgen::prelude::*;

pub const SAMPLE_RATE: f64 = 22050.0;
const FRAME: usize = 1024;
const HOP: usize = 256;
const MIN_HZ: f64 = 65.0;
const MAX_HZ: f64 = 1100.0;
const SILENCE_RMS: f64 = 0.006;

const UNVOICED_COST: f64 = 2.2;
const SWITCH_COST: f64 = 3.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Candidate {
    pub midi: f64,
    pub p: f64,
}

/// pYIN's prior over thresholds: Beta(2, 18) on 0.01 … 1.00, as a CDF.
fn threshold_table() -> [f64; 100] {
    let mut pdf = [0.0; 100];
    for (i, v) in pdf.iter_mut().enumerate() {
        let s = (i + 1) as f64 / 100.0;
        *v = s * (1.0 - s).powi(17);
    }
    let total: f64 = pdf.iter().sum();
    let mut acc = 0.0;
    for v in pdf.iter_mut() {
        acc += *v / total;
        *v = acc;
    }
    pdf
}

/// Reusable state for one frame size: FFT plans and scratch buffers.
pub struct Yin {
    len: usize,
    n: usize,
    fwd: Arc<dyn RealToComplex<f64>>,
    inv: Arc<dyn ComplexToReal<f64>>,
    a: Vec<f64>,
    b: Vec<f64>,
    spec_a: Vec<Complex<f64>>,
    spec_b: Vec<Complex<f64>>,
    corr: Vec<f64>,
    d: Vec<f64>,
    cdf: [f64; 100],
}

impl Yin {
    pub fn new(len: usize) -> Self {
        let n = (len + len / 2).next_power_of_two();
        let mut planner = RealFftPlanner::<f64>::new();
        let fwd = planner.plan_fft_forward(n);
        let inv = planner.plan_fft_inverse(n);
        Yin {
            len,
            n,
            a: fwd.make_input_vec(),
            b: fwd.make_input_vec(),
            spec_a: fwd.make_output_vec(),
            spec_b: fwd.make_output_vec(),
            corr: inv.make_output_vec(),
            d: vec![0.0; len],
            fwd,
            inv,
            cdf: threshold_table(),
        }
    }

    fn threshold_cdf(&self, s: f64) -> f64 {
        if s <= 0.0 {
            return 0.0;
        }
        if s >= 1.0 {
            return 1.0;
        }
        let i = ((s * 100.0).round() as i64 - 1).clamp(0, 99) as usize;
        self.cdf[i]
    }

    /// Cumulative-mean-normalised difference d'(τ) for τ = 0 ..= max_lag + 1.
    fn difference(&mut self, frame: &[f32], max_lag: usize) {
        let w = frame.len() / 2;
        let span = w + max_lag + 1;

        // r(τ) = Σ_{j<w} x[j]·x[j+τ]: correlate the first window with the whole span.
        self.a.fill(0.0);
        self.b.fill(0.0);
        for j in 0..w {
            self.a[j] = frame[j] as f64;
        }
        for j in 0..span {
            self.b[j] = frame[j] as f64;
        }
        self.fwd.process(&mut self.a, &mut self.spec_a).unwrap();
        self.fwd.process(&mut self.b, &mut self.spec_b).unwrap();
        for (sa, sb) in self.spec_a.iter_mut().zip(&self.spec_b) {
            *sa = sa.conj() * sb;
        }
        self.inv.process(&mut self.spec_a, &mut self.corr).unwrap();
        let scale = 1.0 / self.n as f64;

        // e(τ) as a sliding sum of squares.
        let sq = |j: usize| (frame[j] as f64) * (frame[j] as f64);
        let e0: f64 = (0..w).map(sq).sum();
        let mut e = e0;

        self.d[0] = 1.0;
        let mut running = 0.0;
        for tau in 1..=max_lag + 1 {
            e += sq(tau + w - 1) - sq(tau - 1);
            // Rounding can push a near-zero difference slightly negative.
            let sum = (e0 + e - 2.0 * self.corr[tau] * scale).max(0.0);
            running += sum;
            self.d[tau] = if running > 0.0 { sum * tau as f64 / running } else { 1.0 };
        }
    }

    /// One frame of pYIN: pitch candidates with probabilities.
    pub fn candidates(&mut self, frame: &[f32], sample_rate: f64) -> Vec<Candidate> {
        assert_eq!(frame.len(), self.len, "frame length must match Yin::new");
        let w = frame.len() / 2;
        let min_lag = ((sample_rate / MAX_HZ).floor() as usize).max(2);
        let max_lag = (w - 1).min((sample_rate / MIN_HZ).ceil() as usize);
        if min_lag > max_lag {
            return Vec::new();
        }
        self.difference(frame, max_lag);
        let d = &self.d;

        // A threshold s picks the first local minimum under s, so minimum i wins
        // for thresholds in (d_i, lowest earlier minimum].
        let mut out = Vec::new();
        let mut lowest = 1.0;
        for tau in min_lag..=max_lag {
            let (a, b, c) = (d[tau - 1], d[tau], d[tau + 1]);
            if b < a && b <= c && b < lowest {
                let p = self.threshold_cdf(lowest) - self.threshold_cdf(b);
                let denom = 2.0 * (a - 2.0 * b + c);
                let shift = if denom != 0.0 { (a - c) / denom } else { a - c };
                let period = tau as f64 + shift.clamp(-0.5, 0.5);
                let hz = sample_rate / period;
                if p > 0.001 {
                    out.push(Candidate { midi: 69.0 + 12.0 * (hz / 440.0).log2(), p: p * (1.0 - b) });
                }
                lowest = b;
            }
        }
        out
    }
}

pub fn rms(frame: &[f32]) -> f64 {
    if frame.is_empty() {
        return 0.0;
    }
    let sum: f64 = frame.iter().map(|&x| (x as f64) * (x as f64)).sum();
    (sum / frame.len() as f64).sqrt()
}

/// Sparse Viterbi through each frame's candidates plus an "unpitched" state.
pub fn viterbi(frames: &[Vec<Candidate>]) -> Vec<Option<f64>> {
    struct State {
        midi: Option<f64>,
        cost: f64,
        from: usize,
    }
    let mut columns: Vec<Vec<State>> = Vec::with_capacity(frames.len());
    let start = [State { midi: None, cost: 0.0, from: 0 }];
    for cands in frames {
        let p_total: f64 = cands.iter().map(|c| c.p).sum();
        let mut states: Vec<State> = cands
            .iter()
            .map(|c| State { midi: Some(c.midi), cost: -c.p.max(1e-4).ln(), from: 0 })
            .collect();
        let unvoiced = if cands.is_empty() { 0.0 } else { UNVOICED_COST + (p_total * 4.0).ln_1p() };
        states.push(State { midi: None, cost: unvoiced, from: 0 });

        let prev: &[State] = columns.last().map_or(&start[..], |v| &v[..]);
        for s in states.iter_mut() {
            let mut best = f64::INFINITY;
            let mut best_from = 0;
            for (j, p) in prev.iter().enumerate() {
                let t = match (s.midi, p.midi) {
                    (Some(a), Some(b)) => {
                        let jump = (a - b).abs();
                        if jump < 1.0 {
                            jump * 0.5
                        } else {
                            0.5 + (jump - 1.0) * 0.35 + if (jump - 12.0).abs() < 0.6 { 2.0 } else { 0.0 }
                        }
                    }
                    (None, None) => 0.0,
                    _ => SWITCH_COST,
                };
                if p.cost + t < best {
                    best = p.cost + t;
                    best_from = j;
                }
            }
            s.cost += best;
            s.from = best_from;
        }
        columns.push(states);
    }

    let mut path = vec![None; frames.len()];
    let Some(last) = columns.last() else { return path };
    let mut idx = 0;
    for (i, s) in last.iter().enumerate() {
        if s.cost < last[idx].cost {
            idx = i;
        }
    }
    for f in (0..columns.len()).rev() {
        let s = &columns[f][idx];
        path[f] = s.midi;
        idx = s.from;
    }
    path
}

pub struct Frame {
    pub time: f64,
    pub midi: Option<f64>,
    pub rms: f64,
    pub rms_short: f64,
}

/// Track a whole recording (mono, at SAMPLE_RATE).
pub fn track(samples: &[f32]) -> Vec<Frame> {
    let mut t = Tracker::new(samples.to_vec());
    while t.step(usize::MAX) < 1.0 {}
    t.frames()
}

/// Incremental tracker so the page can yield to the browser between slices.
#[wasm_bindgen]
pub struct Tracker {
    samples: Vec<f32>,
    count: usize,
    next: usize,
    yin: Yin,
    cands: Vec<Vec<Candidate>>,
    loud: Vec<(f64, f64)>,
}

#[wasm_bindgen]
impl Tracker {
    #[wasm_bindgen(constructor)]
    pub fn new(samples: Vec<f32>) -> Tracker {
        let count = if samples.len() >= FRAME { (samples.len() - FRAME) / HOP + 1 } else { 0 };
        Tracker {
            samples,
            count,
            next: 0,
            yin: Yin::new(FRAME),
            cands: Vec::with_capacity(count),
            loud: Vec::with_capacity(count),
        }
    }

    /// Analyse up to `frames` more frames; returns progress in 0..=1.
    pub fn step(&mut self, frames: usize) -> f64 {
        let end = self.next.saturating_add(frames).min(self.count);
        for f in self.next..end {
            let start = f * HOP;
            let frame = &self.samples[start..start + FRAME];
            let centre = start + FRAME / 2;
            let loud = rms(frame);
            let short = rms(&self.samples[centre - HOP / 2..centre + HOP / 2]);
            let c = if loud < SILENCE_RMS { Vec::new() } else { self.yin.candidates(frame, SAMPLE_RATE) };
            self.cands.push(c);
            self.loud.push((loud, short));
        }
        self.next = end;
        if self.count == 0 { 1.0 } else { end as f64 / self.count as f64 }
    }

    /// Run Viterbi and return `[time, midi, rms, rmsShort]` per frame, flattened.
    /// Unpitched frames have NaN for midi.
    pub fn finish(&mut self) -> Vec<f32> {
        self.frames()
            .iter()
            .flat_map(|f| [f.time as f32, f.midi.map_or(f32::NAN, |m| m as f32), f.rms as f32, f.rms_short as f32])
            .collect()
    }
}

impl Tracker {
    fn frames(&self) -> Vec<Frame> {
        let path = viterbi(&self.cands);
        path.into_iter()
            .zip(&self.loud)
            .enumerate()
            .map(|(i, (midi, &(rms, rms_short)))| Frame {
                time: (i * HOP + FRAME / 2) as f64 / SAMPLE_RATE,
                midi,
                rms,
                rms_short,
            })
            .collect()
    }
}

/// Live pitch for the recorder meter: candidates for one frame of any length.
#[wasm_bindgen]
pub struct LivePitch {
    yin: Yin,
}

#[wasm_bindgen]
impl LivePitch {
    #[wasm_bindgen(constructor)]
    pub fn new(len: usize) -> LivePitch {
        LivePitch { yin: Yin::new(len) }
    }

    /// Candidates as `[midi, p, midi, p, ...]`.
    pub fn candidates(&mut self, frame: &[f32], sample_rate: f64) -> Vec<f32> {
        self.yin
            .candidates(frame, sample_rate)
            .iter()
            .flat_map(|c| [c.midi as f32, c.p as f32])
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(hz: f64, secs: f64, amp: f32) -> Vec<f32> {
        let n = (secs * SAMPLE_RATE) as usize;
        (0..n).map(|i| amp * (2.0 * std::f64::consts::PI * hz * i as f64 / SAMPLE_RATE).sin() as f32).collect()
    }

    /// The direct O(w·maxLag) sum, as in the TypeScript version.
    fn direct(frame: &[f32], max_lag: usize) -> Vec<f64> {
        let w = frame.len() / 2;
        let mut d = vec![1.0; max_lag + 2];
        let mut running = 0.0;
        for tau in 1..=max_lag + 1 {
            let sum: f64 = (0..w).map(|j| (frame[j] as f64 - frame[j + tau] as f64).powi(2)).sum();
            running += sum;
            d[tau] = if running > 0.0 { sum * tau as f64 / running } else { 1.0 };
        }
        d
    }

    #[test]
    fn fft_difference_matches_direct_sum() {
        let mut x = sine(220.0, 0.1, 0.5);
        for (i, v) in x.iter_mut().enumerate() {
            *v += 0.2 * ((i as f32 * 0.37).sin() * (i as f32 * 0.011).cos());
        }
        for &len in &[1024usize, 2048] {
            let frame = &x[..len];
            let max_lag = (len / 2 - 1).min((SAMPLE_RATE / MIN_HZ).ceil() as usize);
            let mut yin = Yin::new(len);
            yin.difference(frame, max_lag);
            let want = direct(frame, max_lag);
            for tau in 0..=max_lag + 1 {
                assert!((yin.d[tau] - want[tau]).abs() < 1e-9, "len {len} tau {tau}: {} vs {}", yin.d[tau], want[tau]);
            }
        }
    }

    #[test]
    fn finds_pitch_of_sine() {
        for &hz in &[82.41, 220.0, 440.0, 987.77] {
            let x = sine(hz, 0.1, 0.5);
            let mut yin = Yin::new(FRAME);
            let c = yin.candidates(&x[..FRAME], SAMPLE_RATE);
            let best = c.iter().max_by(|a, b| a.p.total_cmp(&b.p)).expect("no candidates");
            let want = 69.0 + 12.0 * (hz / 440.0).log2();
            assert!((best.midi - want).abs() < 0.1, "{hz} Hz: got midi {}, want {want}", best.midi);
        }
    }

    #[test]
    fn silence_and_noise_floor_are_unpitched() {
        let mut x = vec![0.0f32; 4096];
        x.extend(sine(330.0, 0.5, 0.4));
        x.extend(vec![0.0f32; 4096]);
        let frames = track(&x);
        assert!(frames.first().unwrap().midi.is_none());
        assert!(frames.last().unwrap().midi.is_none());
        let want = 69.0 + 12.0 * (330.0f64 / 440.0).log2();
        let mid = &frames[frames.len() / 2];
        assert!((mid.midi.unwrap() - want).abs() < 0.1);
    }

    #[test]
    fn viterbi_ignores_one_frame_octave_slip() {
        let note = |m| vec![Candidate { midi: m, p: 0.8 }];
        let mut frames: Vec<_> = (0..10).map(|_| note(60.0)).collect();
        frames[5] = vec![Candidate { midi: 72.0, p: 0.8 }, Candidate { midi: 60.0, p: 0.3 }];
        let path = viterbi(&frames);
        assert!(path.iter().all(|m| *m == Some(60.0)), "{path:?}");
    }

    #[test]
    fn short_input_gives_no_frames() {
        assert!(track(&[0.1; 100]).is_empty());
    }
}
