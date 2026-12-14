//! Ready lanes rendezvous at each step. No lane has outstanding GPU work
//! when it transfers exclusive ownership of its cache to a group leader.
use crate::{prefill::Rows, *};
use major_metal_core::limits::*;
use std::{
    sync::{
        Mutex,
        atomic::{AtomicU8, Ordering},
        mpsc,
    },
    time::Duration,
};
const COALESCE_MICROS: u64 = 2000;

#[derive(Default)]
pub(crate) struct Batcher {
    count: AtomicU8,
    pending: Mutex<Vec<Step>>,
}
enum Prediction {
    Token(u32),
    Logits(Vec<f32>),
}
struct Step {
    kv: KvCache,
    token: u32,
    greedy: bool,
    reply: mpsc::SyncSender<Result<(KvCache, Prediction)>>,
}
impl Batcher {
    pub fn enter(&self) -> Result<()> {
        self.count
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n < BATCH_LANES_MAX).then_some(n + 1)
            })
            .map_err(|_| Error::Busy)?;
        Ok(())
    }
    pub fn leave(&self) {
        let count = self.count.fetch_sub(1, Ordering::AcqRel);
        assert!(count > 0);
        assert!(count <= BATCH_LANES_MAX);
    }
    fn ready(&self) -> bool {
        self.count.load(Ordering::Acquire) > 1
    }
    fn run(&self, c: &mut Commands<'_>) -> Result<()> {
        std::thread::sleep(Duration::from_micros(COALESCE_MICROS));
        let steps = std::mem::take(&mut *self.pending.lock().map_err(|_| Error::Busy)?);
        let mut senders = Vec::new();
        let mut lanes = Vec::new();
        let mut tokens = Vec::new();
        let mut greedy = Vec::new();
        for step in steps {
            senders.push(step.reply);
            lanes.push(step.kv);
            tokens.push(step.token);
            greedy.push(step.greedy);
        }
        assert!(lanes.len() <= BATCH_LANES_MAX as usize);
        assert!(!lanes.is_empty());
        match c.decode_ready(&mut lanes, &tokens, &greedy) {
            Ok(results) => {
                for ((reply, kv), value) in senders.into_iter().zip(lanes).zip(results) {
                    // A cancelled peer forfeits its cache. All commands are already drained.
                    if reply.send(Ok((kv, value))).is_err() {
                        continue;
                    }
                }
            }
            Err(e) => {
                for reply in senders {
                    if reply.send(Err(e.clone())).is_err() {
                        continue;
                    }
                }
            }
        }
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
        if !batch.ready()
            || state.slab.is_some()
            || state.sparse.is_some()
            || params.loopcd_omega != 0.
        {
            return self.next_token(state, token, prompt, sampler);
        }
        let (reply, rx) = mpsc::sync_channel(1);
        let first = {
            let mut pending = batch.pending.lock().map_err(|_| Error::Busy)?;
            let cache = kv.take().ok_or(Error::Cancelled)?;
            pending.push(Step {
                kv: cache,
                token,
                greedy: params.temperature == 0.,
                reply,
            });
            pending.len() == 1
        };
        if first {
            batch.run(self)?
        }
        let (cache, prediction) = rx.recv().map_err(|_| Error::Cancelled)??;
        *kv = Some(cache);
        match prediction {
            Prediction::Token(t) => Ok(t),
            Prediction::Logits(x) => sampler.sample(&x),
        }
    }
    fn decode_ready(
        &mut self,
        lanes: &mut [KvCache],
        tokens: &[u32],
        greedy: &[bool],
    ) -> Result<Vec<Prediction>> {
        for lane in lanes.iter_mut() {
            lane.grow(self)?
        }
        let histories = self.tile(Rows::Decode(lanes), tokens)?;
        let reserved = self.cursor;
        let mut predictions = Vec::with_capacity(lanes.len());
        for (i, h) in histories.iter().enumerate() {
            self.cursor = reserved;
            let logits = self.head(h)?;
            predictions.push(if greedy[i] {
                Prediction::Token(self.greedy(logits)?)
            } else {
                self.flush()?;
                Prediction::Logits(self.read(&logits)?)
            });
            lanes[i].tokens.push(tokens[i]);
        }
        assert_eq!(predictions.len(), lanes.len());
        assert_eq!(self.cursor, 0);
        Ok(predictions)
    }
}
