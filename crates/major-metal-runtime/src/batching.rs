//! Ready lanes rendezvous at each step. No lane has outstanding GPU work
//! when it transfers exclusive ownership of its cache to a group leader.
use crate::{kv_cache::B, prefill::Rows, *};
use major_metal_core::limits::*;
use std::{
    sync::{Condvar, Mutex, mpsc},
    time::{Duration, Instant},
};
const COALESCE_MICROS: u64 = 2000;
const HEAD_ARENA_HEADROOM: u64 = 8 * MIB;
const RENDEZVOUS_ITERS_MAX: usize = 64;

#[derive(Default)]
struct State {
    lanes: u8,
    decoding: u8,
    pending: Vec<Step>,
}
#[derive(Default)]
pub(crate) struct Batcher {
    state: Mutex<State>,
    wake: Condvar,
}
/// RAII guard marking a lane as actively inside batch-eligible decode.
pub(crate) struct DecodeGuard<'a> {
    batcher: &'a Batcher,
}
impl Drop for DecodeGuard<'_> {
    fn drop(&mut self) {
        self.batcher.leave_decode();
    }
}
enum Prediction {
    Token(u32),
    Logits(Vec<f32>),
}
struct Step {
    kv: KvCache,
    token: u32,
    prompt: bool,
    greedy: bool,
    reply: mpsc::SyncSender<Result<(KvCache, Prediction)>>,
}
impl Batcher {
    pub fn enter(&self) -> Result<()> {
        let mut state = self.state.lock().map_err(|_| Error::Busy)?;
        if state.lanes >= BATCH_LANES_MAX {
            return Err(Error::Busy);
        }
        state.lanes += 1;
        assert!(state.lanes <= BATCH_LANES_MAX);
        Ok(())
    }
    pub fn leave(&self) {
        if let Ok(mut state) = self.state.lock() {
            assert!(state.lanes > 0);
            assert!(state.lanes <= BATCH_LANES_MAX);
            state.lanes -= 1;
            self.wake.notify_all();
        }
    }
    pub fn enter_decode(&self) -> Result<DecodeGuard<'_>> {
        let mut state = self.state.lock().map_err(|_| Error::Busy)?;
        if state.decoding >= BATCH_LANES_MAX {
            return Err(Error::Busy);
        }
        state.decoding += 1;
        assert!(state.decoding <= BATCH_LANES_MAX);
        Ok(DecodeGuard { batcher: self })
    }
    fn leave_decode(&self) {
        if let Ok(mut state) = self.state.lock() {
            assert!(state.decoding > 0);
            assert!(state.decoding <= BATCH_LANES_MAX);
            state.decoding -= 1;
            self.wake.notify_all();
        }
    }
    fn target(state: &State) -> usize {
        usize::from(if state.decoding > 0 {
            state.decoding
        } else {
            state.lanes
        })
        .max(1)
    }
    fn run(&self, c: &mut Commands<'_>) -> Result<()> {
        let deadline = Instant::now() + Duration::from_micros(COALESCE_MICROS);
        let steps = {
            let mut state = self.state.lock().map_err(|_| Error::Busy)?;
            for _ in 0..RENDEZVOUS_ITERS_MAX {
                if state.pending.len() >= Self::target(&state) {
                    break;
                }
                let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                    break;
                };
                if rem.is_zero() {
                    break;
                }
                let (guard, timeout) = self
                    .wake
                    .wait_timeout(state, rem)
                    .map_err(|_| Error::Busy)?;
                state = guard;
                if timeout.timed_out() {
                    break;
                }
            }
            std::mem::take(&mut state.pending)
        };
        assert!(steps.len() <= BATCH_LANES_MAX as usize);
        if steps.is_empty() {
            return Ok(());
        }
        if steps.len() == 1 {
            if let Some(step) = steps.into_iter().next() {
                c.decode_single(step);
            }
            return Ok(());
        }
        // Validate and grow each lane independently so a single bad lane never kills healthy peers.
        let mut senders = Vec::with_capacity(steps.len());
        let mut lanes = Vec::with_capacity(steps.len());
        let mut tokens = Vec::with_capacity(steps.len());
        let mut prompts = Vec::with_capacity(steps.len());
        let mut greedy = Vec::with_capacity(steps.len());
        for mut step in steps {
            if step.token >= VOCAB {
                let _ = step.reply.send(Err(Error::InvalidConfig));
                continue;
            }
            if let Err(e) = step.kv.grow(c) {
                let _ = step.reply.send(Err(e));
                continue;
            }
            senders.push(step.reply);
            lanes.push(step.kv);
            tokens.push(step.token);
            prompts.push(step.prompt);
            greedy.push(step.greedy);
        }
        if lanes.is_empty() {
            return Ok(());
        }
        if lanes.len() == 1 {
            if let (Some(reply), Some(kv), Some(token), Some(prompt), Some(is_greedy)) = (
                senders.into_iter().next(),
                lanes.into_iter().next(),
                tokens.into_iter().next(),
                prompts.into_iter().next(),
                greedy.into_iter().next(),
            ) {
                c.decode_single(Step {
                    kv,
                    token,
                    prompt,
                    greedy: is_greedy,
                    reply,
                });
            }
            return Ok(());
        }
        c.decode_ready(lanes, &tokens, &greedy, senders);
        Ok(())
    }
}
impl Commands<'_> {
    pub(crate) fn predict(
        &mut self,
        kv: &mut Option<KvCache>,
        token: u32,
        prompt: bool,
        sampler: &mut Sampler,
    ) -> Result<u32> {
        let batch = &self.model.batcher;
        let state = kv.as_mut().ok_or(Error::Cancelled)?;
        let params = sampler.params();
        if state.slab.is_some() || state.sparse.is_some() || params.loopcd_omega != 0. {
            return self.next_token(state, token, prompt, sampler);
        }
        let (reply, rx) = mpsc::sync_channel(1);
        let first = {
            let mut guard = batch.state.lock().map_err(|_| Error::Busy)?;
            let eligible = Batcher::target(&guard);
            if eligible <= 1 && guard.pending.is_empty() {
                drop(guard);
                return self.next_token(state, token, prompt, sampler);
            }
            let cache = kv.take().ok_or(Error::Cancelled)?;
            guard.pending.push(Step {
                kv: cache,
                token,
                prompt,
                greedy: params.temperature == 0.,
                reply,
            });
            let first = guard.pending.len() == 1;
            if !first && guard.pending.len() >= eligible {
                batch.wake.notify_all();
            }
            first
        };
        if first {
            batch.run(self)?;
        }
        let (cache, prediction) = rx.recv().map_err(|_| Error::Cancelled)??;
        *kv = Some(cache);
        match prediction {
            Prediction::Token(t) => Ok(t),
            Prediction::Logits(x) => sampler.sample(&x),
        }
    }
    fn decode_single(&mut self, mut step: Step) {
        let result = if step.greedy {
            Sampler::new(SamplingParams {
                temperature: 0.,
                ..Default::default()
            })
            .and_then(|mut s| self.next_token(&mut step.kv, step.token, step.prompt, &mut s))
            .map(Prediction::Token)
        } else {
            self.forward(&mut step.kv, step.token, step.prompt, 0.)
                .map(Prediction::Logits)
        };
        let reply = match result {
            Ok(pred) => Ok((step.kv, pred)),
            Err(e) => Err(e),
        };
        let _ = step.reply.send(reply);
    }
    fn decode_ready(
        &mut self,
        mut lanes: Vec<KvCache>,
        tokens: &[u32],
        greedy: &[bool],
        senders: Vec<mpsc::SyncSender<Result<(KvCache, Prediction)>>>,
    ) {
        let histories = match self.tile(Rows::Decode(&mut lanes), tokens) {
            Ok(h) => h,
            Err(e) => {
                for reply in senders {
                    let _ = reply.send(Err(e.clone()));
                }
                return;
            }
        };
        let reserved = self.cursor;
        let n = lanes.len();
        let mut results: Vec<Option<Result<Prediction>>> = (0..n).map(|_| None).collect();
        let mut i = 0;
        for _ in 0..=2 * n {
            if i >= n {
                break;
            }
            self.cursor = reserved;
            // A lone trailing greedy lane uses GPU argmax directly without logit readback.
            if i + 1 == n && greedy[i] {
                let outcome = self
                    .head(&histories[i])
                    .and_then(|logits| self.greedy(logits))
                    .map(Prediction::Token);
                if outcome.is_err() {
                    let _ = self.flush();
                }
                results[i] = Some(outcome);
                break;
            }
            let mut batch_logits: Vec<(usize, B)> = Vec::new();
            for _ in 0..n {
                if i >= n {
                    break;
                }
                if !batch_logits.is_empty()
                    && ARENA_BYTES.saturating_sub(self.cursor) < HEAD_ARENA_HEADROOM
                {
                    break;
                }
                match self.head(&histories[i]) {
                    Ok(logits) => {
                        batch_logits.push((i, logits));
                        i += 1;
                    }
                    Err(e) => {
                        if batch_logits.is_empty() {
                            let _ = self.flush();
                            results[i] = Some(Err(e));
                            i += 1;
                        }
                        break;
                    }
                }
            }
            if batch_logits.is_empty() {
                continue;
            }
            match self.flush() {
                Ok(_) => {
                    for (idx, logits) in batch_logits {
                        let outcome = self.read(&logits).and_then(|vals| {
                            if greedy[idx] {
                                argmax(&vals).map(Prediction::Token)
                            } else {
                                Ok(Prediction::Logits(vals))
                            }
                        });
                        results[idx] = Some(outcome);
                    }
                }
                Err(e) => {
                    for (idx, _) in batch_logits {
                        results[idx] = Some(Err(e.clone()));
                    }
                }
            }
        }
        self.cursor = 0;
        assert_eq!(results.len(), n);
        assert_eq!(self.cursor, 0);
        for (((reply, mut kv), token), outcome) in senders
            .into_iter()
            .zip(lanes)
            .zip(tokens.iter().copied())
            .zip(results)
        {
            match outcome.unwrap_or(Err(Error::Cancelled)) {
                Ok(pred) => {
                    kv.tokens.push(token);
                    // A cancelled peer forfeits its cache. All commands are already drained.
                    let _ = reply.send(Ok((kv, pred)));
                }
                Err(e) => {
                    let _ = reply.send(Err(e));
                }
            }
        }
    }
}
#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use major_metal_core::{ports::*, *};
    use std::sync::{Arc, Barrier, Mutex};

    struct MemFile(Vec<u8>);
    impl MappedFile for MemFile {
        fn len_bytes(&self) -> Bytes {
            Bytes(self.0.len() as u64)
        }
        fn as_slice(&self) -> &[u8] {
            &self.0
        }
        fn page_size_bytes(&self) -> u32 {
            4096
        }
    }
    #[derive(Default)]
    struct MockGpu;
    impl ComputeBackend for MockGpu {
        fn capability_tier(&self) -> MetalCapabilityTier {
            MetalCapabilityTier::Metal3Simdgroup
        }
        fn alloc_shared(&self, len: Bytes) -> std::result::Result<BufferHandle, BackendError> {
            Ok(BufferHandle(Arc::new(Mutex::new(vec![
                0u8;
                usize::try_from(
                    len.0
                )
                .unwrap()
            ]))))
        }
        fn read_shared(
            &self,
            h: &BufferHandle,
            at: Bytes,
            dst: &mut [u8],
        ) -> std::result::Result<(), BackendError> {
            let buf =
                h.0.downcast_ref::<Mutex<Vec<u8>>>()
                    .unwrap()
                    .lock()
                    .unwrap();
            let r = at
                .range(Bytes(dst.len() as u64), Bytes(buf.len() as u64))
                .map_err(|_| BackendError::Bounds)?;
            dst.copy_from_slice(&buf[r]);
            Ok(())
        }
        fn write_shared(
            &self,
            h: &BufferHandle,
            at: Bytes,
            src: &[u8],
        ) -> std::result::Result<(), BackendError> {
            let mut buf =
                h.0.downcast_ref::<Mutex<Vec<u8>>>()
                    .unwrap()
                    .lock()
                    .unwrap();
            let r = at
                .range(Bytes(src.len() as u64), Bytes(buf.len() as u64))
                .map_err(|_| BackendError::Bounds)?;
            buf[r].copy_from_slice(src);
            Ok(())
        }
        fn wrap_mmap_nocopy(
            &self,
            _: Arc<dyn MappedFile>,
        ) -> std::result::Result<BufferHandle, BackendError> {
            self.alloc_shared(Bytes(16))
        }
        fn begin_command_batch(&self) -> std::result::Result<CommandBatchId, BackendError> {
            Err(BackendError::Command)
        }
        fn encode_dispatch(
            &self,
            _: CommandBatchId,
            _: &KernelDispatchPlan,
            _: &[BufferBinding],
        ) -> std::result::Result<(), BackendError> {
            Err(BackendError::Command)
        }
        fn encode_barrier(&self, _: CommandBatchId) -> std::result::Result<(), BackendError> {
            Err(BackendError::Command)
        }
        fn commit_async(&self, _: CommandBatchId) -> std::result::Result<(), BackendError> {
            Err(BackendError::Command)
        }
        fn wait_batch(&self, _: CommandBatchId) -> std::result::Result<Milliseconds, BackendError> {
            Err(BackendError::Command)
        }
        fn commit_and_wait(
            &self,
            _: CommandBatchId,
        ) -> std::result::Result<Milliseconds, BackendError> {
            Err(BackendError::Command)
        }
        fn discard_uncommitted(&self, _: CommandBatchId) -> std::result::Result<(), BackendError> {
            Err(BackendError::Command)
        }
    }

    fn test_weights() -> Arc<Weights> {
        let gpu = Arc::new(MockGpu);
        let file = Arc::new(MemFile(vec![b'a'; 16]));
        let mut directory = major_metal_format::Directory::new();
        directory.insert(
            "t".into(),
            major_metal_format::Tensor {
                tag: 0,
                dims: vec![4],
                offset: 0,
                length: 16,
            },
        );
        let gguf = major_metal_format::Gguf {
            manifest: ModelManifest {
                id: ModelId::generate(&SystemIds),
                file_path: "mem".into(),
                file_size_bytes: Bytes(16),
                weight_family: WeightFamily::BlockQuant,
                bits_per_weight: 4.0,
                trellis_tensors: Default::default(),
                quant_tensors: Default::default(),
            },
            tokenizer: TokenizerData {
                vocab: TokenizerVocab {
                    id: TokenizerId::generate(&SystemIds),
                    vocab_size: 1,
                    bos_token_id: 0,
                    eos_token_id: 0,
                    eot_token_id: 0,
                    think_start_token_id: 0,
                    think_end_token_id: 0,
                    merge_count: 0,
                },
                tokens: vec![std::str::from_utf8(file.as_slice()).unwrap()],
                merges: vec![],
            },
            directory,
            layers: std::array::from_fn(|_| Default::default()),
        };
        Arc::new(Weights::bind(gpu, file.clone(), gguf).unwrap())
    }

    #[test]
    fn failing_lane_does_not_kill_healthy_peer() {
        let w = test_weights();
        let cfg = KvCacheConfig {
            kv_mode: KvMode::WhtKv4,
            max_context_tokens: Tokens(64),
            kv_disk_spill: false,
        };
        // Register two concurrent batch-eligible decode lanes.
        w.batcher.enter().unwrap();
        w.batcher.enter().unwrap();
        let g1 = w.batcher.enter_decode().unwrap();
        let g2 = w.batcher.enter_decode().unwrap();

        let mut full_kv = KvCache::new(&w, cfg).unwrap();
        full_kv.tokens.resize(64, 1); // At max context -> grow() fails with Error::Context.
        let healthy_kv = KvCache::new(&w, cfg).unwrap();

        let barrier = Arc::new(Barrier::new(2));
        let (w1, b1) = (w.clone(), barrier.clone());
        let t1 = std::thread::spawn(move || {
            let mut c = Commands::new(&w1).unwrap();
            let mut s = Sampler::new(SamplingParams {
                temperature: 0.,
                ..Default::default()
            })
            .unwrap();
            let mut kv = Some(full_kv);
            b1.wait();
            c.predict(&mut kv, 1, false, &mut s)
        });
        let (w2, b2) = (w.clone(), barrier.clone());
        let t2 = std::thread::spawn(move || {
            let mut c = Commands::new(&w2).unwrap();
            let mut s = Sampler::new(SamplingParams {
                temperature: 0.,
                ..Default::default()
            })
            .unwrap();
            let mut kv = Some(healthy_kv);
            b2.wait();
            c.predict(&mut kv, 1, false, &mut s)
        });
        let r1 = t1.join().unwrap();
        let r2 = t2.join().unwrap();
        drop(g1);
        drop(g2);
        w.batcher.leave();
        w.batcher.leave();

        // Failing lane receives Error::Context; healthy lane advances past grow() into model execution
        // (reaching Error::Missing on the minimal mock directory) rather than receiving Error::Context.
        assert_eq!(r1, Err(Error::Context));
        assert_eq!(r2, Err(Error::Missing));
    }
}
