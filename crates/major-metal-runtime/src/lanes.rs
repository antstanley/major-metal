use crate::{Commands, Error, KvCache, Result, Sampler, SamplingParams, Weights};
use major_metal_core::{limits::*, *};
use std::time::Instant;

/// Materialization time includes the last prompt token and its first prediction.
#[derive(Debug, Clone, Copy)]
pub struct PrefillStats {
    pub prompt_tokens: Tokens,
    pub chunk_tokens: Tokens,
    pub prefill_ms: Milliseconds,
    pub prefill_tok_s: f64,
}
#[derive(Debug, Clone, Copy)]
pub struct DecodeStepStats {
    pub generated_tokens: Tokens,
    pub active_lanes: u8,
    pub decode_ms: Milliseconds,
    pub decode_tok_s: f64,
    pub agg_decode_tok_s: f64,
}
impl DecodeStepStats {
    /// Aggregate a measured interval across active lanes.
    pub fn measured(tokens: Tokens, lanes: u8, ms: Milliseconds) -> Result<Self> {
        if !ms.0.is_finite() || ms.0 <= 0. || !(1..=BATCH_LANES_MAX).contains(&lanes) {
            return Err(Error::InvalidConfig);
        }
        let rate = tokens.0 as f64 * 1000. / ms.0;
        if !rate.is_finite() {
            return Err(Error::NonFinite);
        }
        assert!(rate >= 0.);
        assert!(lanes > 0);
        Ok(Self {
            generated_tokens: tokens,
            active_lanes: lanes,
            decode_ms: ms,
            decode_tok_s: rate / f64::from(lanes),
            agg_decode_tok_s: rate,
        })
    }
}
pub struct Generation {
    pub prefill: PrefillStats,
    pub decode: DecodeStepStats,
    pub stopped: bool,
}
#[derive(Debug, Clone, Copy)]
pub struct Request<'a> {
    pub prompt: &'a [u32],
    pub max_tokens: Tokens,
    pub sampling: SamplingParams,
    pub stops: &'a [u32],
}
impl Request<'_> {
    pub fn validate(&self, context: Tokens, used: Tokens) -> Result<()> {
        self.sampling.validate()?;
        if self.prompt.is_empty()
            || !(1..=GENERATE_MAX_TOKENS_CAP).contains(&self.max_tokens.0)
            || self.prompt.iter().chain(self.stops).any(|id| *id >= VOCAB)
        {
            return Err(Error::InvalidConfig);
        }
        if used
            .0
            .checked_add(self.prompt.len() as u64)
            .and_then(|n| n.checked_add(self.max_tokens.0))
            .is_none_or(|n| n > context.0)
        {
            return Err(Error::Context);
        }
        assert!(context > used);
        assert!(self.max_tokens.0 <= context.0);
        Ok(())
    }
}
/// A lane owns all mutable KV. Only the last predicted token is pending when paused.
pub struct Lane<'a> {
    c: Commands<'a>,
    kv: Option<KvCache>,
    state: SessionState,
    chunk: Tokens,
}
fn elapsed(start: Instant) -> Milliseconds {
    let value = start.elapsed().as_secs_f64() * 1000.;
    assert!(value.is_finite());
    assert!(value >= 0.);
    Milliseconds(value.max(0.000001))
}
impl<'a> Lane<'a> {
    pub fn new(model: &'a Weights, kv: KvCache, chunk: Tokens) -> Result<Self> {
        if kv.owner != model.manifest.id {
            return Err(Error::Provenance);
        }
        if !matches!(chunk.0, 32 | 64 | 128 | 256 | 512 | 1024) || !kv.tokens.is_empty() {
            return Err(Error::InvalidConfig);
        }
        let state = SessionState::new(model.manifest.id, kv.config.max_context_tokens, &SystemIds)?;
        let c = Commands::new(model)?;
        model.batcher.enter()?;
        assert_eq!(state.progress().0, SessionPhase::Idle);
        assert!(kv.len() <= kv.config.max_context_tokens.0);
        Ok(Self {
            c,
            kv: Some(kv),
            state,
            chunk,
        })
    }
    pub fn slab_stats(&self) -> Result<Option<crate::SlabCacheStats>> {
        self.kv
            .as_ref()
            .ok_or(Error::Cancelled)?
            .slab_stats(self.c.model)
    }
    pub fn context(&self) -> &[u32] {
        self.kv.as_ref().map_or(&[], |kv| &kv.tokens)
    }
    /// The callback observes None between prompt steps and Some(id) for emitted tokens.
    /// Returning false cancels the lane after its current completion point.
    pub fn generate(
        &mut self,
        r: Request<'_>,
        mut event: impl FnMut(Option<u32>) -> bool,
    ) -> Result<Generation> {
        let kv = self.kv.as_ref().ok_or(Error::Cancelled)?;
        r.validate(kv.config.max_context_tokens, Tokens(kv.len()))?;
        self.state.transition(SessionPhase::Prefilling)?;
        if self.state.progress().1.0 == 0 {
            self.state.advance(Tokens(kv.len()))?;
        }
        let result = self.steps(r, &mut event);
        if result.is_err()
            && let Some(slab) = self.kv.as_ref().and_then(|kv| kv.slab.as_ref())
        {
            slab.discard_pending();
        }
        let next = if result.is_ok() {
            SessionPhase::Paused
        } else {
            SessionPhase::Failed(ErrorEnvelope {
                code: "generation_failed",
                message: "Generation stopped",
            })
        };
        self.state.transition(next)?;
        assert!(result.is_err() || self.kv.is_some());
        assert_eq!(self.state.progress().0, next);
        result
    }
    fn steps(
        &mut self,
        r: Request<'_>,
        event: &mut impl FnMut(Option<u32>) -> bool,
    ) -> Result<Generation> {
        let mut sampler = Sampler::new(r.sampling)?;
        let start = Instant::now();
        let (last, interior) = r.prompt.split_last().ok_or(Error::InvalidConfig)?;
        for chunk in interior.chunks(usize::try_from(self.chunk.0)?) {
            let mut done = 0;
            for _ in 0..chunk.len() {
                if done >= chunk.len() {
                    break;
                }
                if !event(None) {
                    return Err(Error::Cancelled);
                }
                let kv = self.kv.as_mut().ok_or(Error::Cancelled)?;
                let n = self.c.prefill(kv, &chunk[done..])?;
                done += n;
                self.state.advance(Tokens(n as u64))?;
            }
        }
        if !event(None) {
            return Err(Error::Cancelled);
        }
        let model = self.c.model;
        let batch_eligible = self
            .kv
            .as_ref()
            .is_some_and(|kv| kv.slab.is_none() && kv.sparse.is_none())
            && r.sampling.loopcd_omega == 0.;
        let _decode_guard = if batch_eligible {
            Some(model.batcher.enter_decode()?)
        } else {
            None
        };
        let mut token = self.c.predict(&mut self.kv, *last, true, &mut sampler)?;
        self.state.advance(Tokens(1))?;
        let ms = elapsed(start);
        let prefill = PrefillStats {
            prompt_tokens: Tokens(r.prompt.len() as u64),
            chunk_tokens: self.chunk,
            prefill_ms: ms,
            prefill_tok_s: r.prompt.len() as f64 * 1000. / ms.0,
        };
        self.state.transition(SessionPhase::Decoding)?;
        let mut count = 0u64;
        let start = Instant::now();
        for i in 0..r.max_tokens.0 {
            if i > 0 {
                token = self.c.predict(&mut self.kv, token, false, &mut sampler)?;
                self.state.advance(Tokens(1))?;
            }
            if r.stops.contains(&token) {
                break;
            }
            if !event(Some(token)) {
                return Err(Error::Cancelled);
            }
            count += 1;
        }
        // The first prediction is timed under prefill. Only count decode iterations in rates.
        let mut decode =
            DecodeStepStats::measured(Tokens(count.saturating_sub(1)), 1, elapsed(start))?;
        decode.generated_tokens = Tokens(count);
        assert_eq!(
            self.state.progress().1.0,
            self.kv.as_ref().ok_or(Error::Cancelled)?.len()
        );
        assert!(count <= r.max_tokens.0);
        Ok(Generation {
            prefill,
            decode,
            stopped: count < r.max_tokens.0,
        })
    }
}
impl Drop for Lane<'_> {
    fn drop(&mut self) {
        self.c.model.batcher.leave()
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn admission_counts_prefix_and_generation() {
        let r = Request {
            prompt: &[2, 3],
            stops: &[1],
            sampling: SamplingParams::default(),
            max_tokens: Tokens(4),
        };
        assert!(r.validate(Tokens(10), Tokens(4)).is_ok());
        assert_eq!(r.validate(Tokens(10), Tokens(5)), Err(Error::Context));
        assert!(r.validate(Tokens(10), Tokens(u64::MAX)).is_err());
        let d = DecodeStepStats::measured(Tokens(4), 2, Milliseconds(500.)).unwrap();
        assert_eq!(d.decode_tok_s, 4.);
        assert_eq!(d.agg_decode_tok_s, 8.);
    }
}
