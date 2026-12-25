use crate::{Error, Result, argmax};
use major_metal_core::{IdSource, ParityId, Tokens, limits::*};
/// A supplemental oracle always gets a separate report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReferenceEngine {
    LlamaCppMach,
    LlamaCpp,
    Erisinky,
}
/// Aggregate over identical teacher-forced prefixes, with KL(reference || candidate).
#[derive(Debug)]
pub struct ParityReport {
    pub id: ParityId,
    pub reference_engine: ReferenceEngine,
    pub tokens_checked: Tokens,
    pub exact_argmax_matches: Tokens,
    pub max_logit_diff: f64,
    pub max_kl_divergence: f64,
    pub passed: bool,
}
fn partition(xs: &[f32], top: u32) -> f64 {
    let max = f64::from(xs[top as usize]);
    let sum = xs.iter().map(|x| (f64::from(*x) - max).exp()).sum::<f64>();
    assert!(sum.is_finite());
    assert!(sum >= 1.);
    max + sum.ln()
}
impl ParityReport {
    /// Start an empty, failing report. Only a valid nonempty comparison can pass.
    pub fn new(engine: ReferenceEngine, source: &impl IdSource) -> Self {
        Self {
            id: ParityId::generate(source),
            reference_engine: engine,
            tokens_checked: Tokens(0),
            exact_argmax_matches: Tokens(0),
            max_logit_diff: 0.,
            max_kl_divergence: 0.,
            passed: false,
        }
    }
    /// One row for the same token prefix. Padded logits never contribute.
    pub fn compare(&mut self, reference: &[f32], candidate: &[f32], max_kl: f64) -> Result<()> {
        self.passed = false;
        if !(0.0..=0.01).contains(&max_kl) || self.exact_argmax_matches > self.tokens_checked {
            return Err(Error::Reference);
        }
        let a = reference.get(..VOCAB as usize).ok_or(Error::Reference)?;
        let b = candidate.get(..VOCAB as usize).ok_or(Error::Reference)?;
        let (i, j) = (argmax(a)?, argmax(b)?);
        let (za, zb) = (partition(a, i), partition(b, j));
        let mut kl = 0.;
        for (&x, &y) in a.iter().zip(b) {
            let (x, y) = (f64::from(x), f64::from(y));
            self.max_logit_diff = self.max_logit_diff.max((x - y).abs());
            kl += (x - za).exp() * ((x - za) - (y - zb));
        }
        if !kl.is_finite() {
            return Err(Error::NonFinite);
        }
        self.max_kl_divergence = self.max_kl_divergence.max(kl);
        self.tokens_checked.0 = self.tokens_checked.0.checked_add(1).ok_or(Error::Limit)?;
        self.exact_argmax_matches.0 += u64::from(i == j);
        self.passed = self.exact_argmax_matches == self.tokens_checked
            && self.max_logit_diff <= 0.05
            && self.max_kl_divergence <= max_kl;
        assert!(self.tokens_checked.0 > 0);
        assert!(self.exact_argmax_matches <= self.tokens_checked);
        Ok(())
    }
}

/// Read exact little-endian (input token, usable logits) rows in prefix order.
/// The caller selects the oracle. The model always consumes the reference prefix.
pub fn check_dump(
    model: &crate::Weights,
    cache: &mut crate::KvCache,
    mut input: impl std::io::Read,
    engine: ReferenceEngine,
    max_kl: f64,
) -> Result<ParityReport> {
    use major_metal_core::{SystemIds, WeightFamily};
    if !cache.is_empty()
        || !(0.0..=0.01).contains(&max_kl)
        || matches!(
            (model.manifest.weight_family, engine),
            (WeightFamily::Trellis, ReferenceEngine::LlamaCpp)
                | (WeightFamily::BlockQuant, ReferenceEngine::LlamaCppMach)
                | (WeightFamily::Fv51, _)
        )
    {
        return Err(Error::Reference);
    }
    let mut report = ParityReport::new(engine, &SystemIds);
    let mut bytes = vec![0; VOCAB as usize * 4];
    let mut commands = crate::Commands::new(model)?;
    for _ in 0..=cache.config.max_context_tokens.0 {
        let mut id = [0u8; 4];
        if input.read(&mut id[..1]).map_err(|_| Error::Reference)? == 0 {
            if report.tokens_checked.0 == 0 {
                return Err(Error::Reference);
            }
            return Ok(report);
        }
        input
            .read_exact(&mut id[1..])
            .map_err(|_| Error::Reference)?;
        input.read_exact(&mut bytes).map_err(|_| Error::Reference)?;
        let reference: Vec<_> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v))
            .collect();
        let logits = commands.forward(cache, u32::from_le_bytes(id), true, 0.)?;
        report.compare(&reference, &logits, max_kl)?;
        assert_eq!(report.tokens_checked.0, cache.len());
        assert_eq!(logits.len(), reference.len());
    }
    Err(Error::Context)
}
