use crate::{Error, Result};
use major_metal_core::limits::*;
/// One sampling policy per lane. Zero temperature is deterministic.
#[derive(Debug, Clone, Copy)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub seed: u64,
    pub loopcd_omega: f32,
}
impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 1.,
            top_p: 1.,
            top_k: 0,
            seed: 0,
            loopcd_omega: 0.,
        }
    }
}
impl SamplingParams {
    /// Reject invalid numbers before allocating a lane.
    pub fn validate(&self) -> Result<()> {
        if !self.temperature.is_finite()
            || self.temperature < 0.
            || !(self.top_p > 0. && self.top_p <= 1.)
            || self.top_k > SAMPLER_TOP_K_MAX
            || !(LOOPCD_OMEGA_MIN..=LOOPCD_OMEGA_MAX).contains(&self.loopcd_omega)
        {
            return Err(Error::InvalidConfig);
        }
        assert!(self.top_p.is_finite());
        assert!(self.loopcd_omega.is_finite());
        Ok(())
    }
}
/// Lowest-ID tie break. Supply only usable logits.
pub fn argmax(values: &[f32]) -> Result<u32> {
    if values.is_empty() || values.len() > VOCAB as usize {
        return Err(Error::InvalidConfig);
    }
    let mut best = 0;
    for (i, x) in values.iter().enumerate() {
        if !x.is_finite() {
            return Err(Error::NonFinite);
        }
        if *x > values[best] {
            best = i;
        }
    }
    assert!(best < values.len());
    assert!(values[best].is_finite());
    Ok(u32::try_from(best)?)
}
/// Apply the contrastive correction only when the second projection was requested.
pub fn contrast(final_pass: &mut [f32], second: &[f32], omega: f32) -> Result<()> {
    if omega == 0. {
        return Ok(());
    }
    if !(LOOPCD_OMEGA_MIN..=LOOPCD_OMEGA_MAX).contains(&omega) || final_pass.len() != second.len() {
        return Err(Error::InvalidConfig);
    }
    for (a, b) in final_pass.iter_mut().zip(second) {
        *a = (1. + omega) * *a - omega * b;
        if !a.is_finite() {
            return Err(Error::NonFinite);
        }
    }
    assert!(omega > 0.);
    assert_eq!(final_pass.len(), second.len());
    Ok(())
}
/// Below this scaled logit delta, `exp(d) < 1.3e-24` adds zero ULPs to `sum >= 1.0` in `f64`.
const LOGIT_EXP_CUTOFF: f64 = -55.0;

/// Deterministic SplitMix64 stream. Reuse for successive tokens within one generation.
pub struct Sampler {
    params: SamplingParams,
    state: u64,
    scratch: Vec<(usize, f64)>,
}
impl Sampler {
    pub fn new(params: SamplingParams) -> Result<Self> {
        params.validate()?;
        Ok(Self {
            params,
            state: params.seed,
            scratch: Vec::new(),
        })
    }
    pub(crate) fn params(&self) -> SamplingParams {
        self.params
    }
    fn uniform(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut n = self.state;
        for (shift, multiplier) in [(30, 0xbf58_476d_1ce4_e5b9), (27, 0x94d0_49bb_1331_11eb)] {
            n = (n ^ (n >> shift)).wrapping_mul(multiplier);
        }
        let u = ((n ^ (n >> 31)) >> 11) as f64 / (1u64 << 53) as f64;
        assert!(u >= 0.);
        assert!(u < 1.);
        u
    }
    /// Truncate padding, apply top-k, then the shortest prefix reaching top-p mass.
    pub fn sample(&mut self, logits: &[f32]) -> Result<u32> {
        let values = &logits[..logits.len().min(VOCAB as usize)];
        let best = argmax(values)?;
        if self.params.temperature == 0. {
            return Ok(best);
        }
        let max = f64::from(values[best as usize]);
        let temp = f64::from(self.params.temperature);
        self.scratch.clear();
        let k = self.params.top_k as usize;
        if k == 0 && self.params.top_p >= 1.0 {
            let mut sum = 0.;
            for (i, &x) in values.iter().enumerate() {
                let d = (f64::from(x) - max) / temp;
                if d >= LOGIT_EXP_CUTOFF {
                    sum += d.exp();
                    self.scratch.push((i, sum));
                }
            }
            assert!(sum >= 1.);
            assert!(sum.is_finite());
            assert!(!self.scratch.is_empty());
            let last = self.scratch.len() - 1;
            let draw = self.uniform() * self.scratch[last].1;
            let index = self.scratch.partition_point(|(_, x)| *x <= draw).min(last);
            return Ok(u32::try_from(self.scratch[index].0)?);
        }
        for (i, &x) in values.iter().enumerate() {
            let xf = f64::from(x);
            if (xf - max) / temp >= LOGIT_EXP_CUTOFF {
                self.scratch.push((i, xf));
            }
        }
        assert!(!self.scratch.is_empty());
        let compare = |a: &(usize, f64), b: &(usize, f64)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        if k != 0 && k < self.scratch.len() {
            self.scratch.select_nth_unstable_by(k, compare);
            self.scratch.truncate(k);
        }
        self.scratch.sort_unstable_by(compare);
        let mut sum = 0.;
        for (_, x) in &mut self.scratch {
            sum += ((*x - max) / temp).exp();
            *x = sum;
        }
        assert!(sum >= 1.);
        assert!(sum.is_finite());
        let cutoff = sum * f64::from(self.params.top_p);
        let last = self
            .scratch
            .partition_point(|(_, x)| *x < cutoff)
            .min(self.scratch.len() - 1);
        let draw = self.uniform() * self.scratch[last].1;
        let index = self.scratch.partition_point(|(_, x)| *x <= draw).min(last);
        Ok(u32::try_from(self.scratch[index].0)?)
    }
}
#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    fn reference_sorted_sample(params: SamplingParams, state: &mut u64, logits: &[f32]) -> u32 {
        let values = &logits[..logits.len().min(VOCAB as usize)];
        let best = argmax(values).unwrap();
        if params.temperature == 0. {
            return best;
        }
        let max = f64::from(values[best as usize]);
        let mut scores: Vec<_> = values
            .iter()
            .enumerate()
            .map(|(i, x)| (i, f64::from(*x)))
            .collect();
        let compare = |a: &(usize, f64), b: &(usize, f64)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        let k = params.top_k as usize;
        if k != 0 && k < scores.len() {
            scores.select_nth_unstable_by(k, compare);
            scores.truncate(k);
        }
        scores.sort_unstable_by(compare);
        let mut sum = 0.;
        for (_, x) in &mut scores {
            sum += ((*x - max) / f64::from(params.temperature)).exp();
            *x = sum;
        }
        let cutoff = sum * f64::from(params.top_p);
        let last = scores.partition_point(|(_, x)| *x < cutoff);
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut n = *state;
        for (shift, multiplier) in [(30, 0xbf58_476d_1ce4_e5b9), (27, 0x94d0_49bb_1331_11eb)] {
            n = (n ^ (n >> shift)).wrapping_mul(multiplier);
        }
        let u = ((n ^ (n >> 31)) >> 11) as f64 / (1u64 << 53) as f64;
        let draw = u * scores[last].1;
        let index = scores.partition_point(|(_, x)| *x <= draw).min(last);
        u32::try_from(scores[index].0).unwrap()
    }

    #[test]
    fn prefiltered_sampling_matches_full_vocab_seeded() {
        let mut logits = vec![-200.0f32; 4096];
        for (i, v) in [10.0, 9.8, 9.2, 8.5, 7.0, 5.0, -40.0, -50.0, -100.0]
            .into_iter()
            .enumerate()
        {
            logits[i * 37] = v;
        }
        for params in [
            SamplingParams {
                temperature: 0.8,
                top_p: 0.9,
                top_k: 0,
                seed: 123,
                loopcd_omega: 0.,
            },
            SamplingParams {
                temperature: 1.0,
                top_p: 1.0,
                top_k: 32,
                seed: 456,
                loopcd_omega: 0.,
            },
            SamplingParams {
                temperature: 0.5,
                top_p: 0.95,
                top_k: 16,
                seed: 789,
                loopcd_omega: 0.,
            },
        ] {
            let mut sampler = Sampler::new(params).unwrap();
            let mut ref_state = params.seed;
            for _ in 0..100 {
                let got = sampler.sample(&logits).unwrap();
                let expected = reference_sorted_sample(params, &mut ref_state, &logits);
                assert_eq!(got, expected);
            }
            assert!(sampler.scratch.len() <= 32);
        }

        // Unfiltered fast-path (top_k == 0, top_p == 1.0) is deterministic and never picks pruned outliers.
        let p = SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            seed: 99,
            loopcd_omega: 0.,
        };
        let (mut a, mut b) = (Sampler::new(p).unwrap(), Sampler::new(p).unwrap());
        for _ in 0..100 {
            let t = a.sample(&logits).unwrap();
            assert_eq!(t, b.sample(&logits).unwrap());
            assert!(logits[t as usize] > -100.0);
        }
    }
}
