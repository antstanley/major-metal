//! A microbatch shares projection dispatches. Per-row operations retain causal
//! convolution order and layer-local KV ownership. Hidden states alternate between banks.
use crate::{
    engine::History,
    kv_cache::{B, region},
    *,
};
use major_metal_core::{abi::Args, limits::*, *};
const E: u64 = EMBEDDING as u64 * 4;
const HISTORY_ROWS: u64 = 7;
const TILE: usize = BATCH_LANES_MAX as usize;
fn one() -> Args {
    Args {
        batch: 1,
        ..Default::default()
    }
}
fn row(b: &B, i: usize, bytes: u64) -> Result<B> {
    region(b, i as u64 * bytes, bytes)
}

pub(crate) enum Rows<'a> {
    Prompt(&'a mut KvCache),
    Decode(&'a mut [KvCache]),
}
impl Rows<'_> {
    fn at<T>(&mut self, i: usize, f: impl FnOnce(&KvCache) -> Result<T>) -> Result<T> {
        match self {
            Self::Decode(lanes) => f(lanes.get(i).ok_or(Error::Context)?),
            Self::Prompt(cache) => {
                assert_eq!(cache.tile_offset, 0);
                assert!(i < TILE);
                cache.tile_offset = i as u64;
                let result = f(cache);
                cache.tile_offset = 0;
                result
            }
        }
    }
}
struct Projections {
    q: B,
    k: B,
    v: B,
    rel: B,
    gate: B,
    extra: Option<(B, B)>,
}
struct Block {
    h: Vec<History>,
    messages: Vec<Option<B>>,
}
impl Commands<'_> {
    fn stack(&mut self, rows: &[B]) -> Result<B> {
        let width = rows.first().ok_or(Error::InvalidConfig)?.extent_bytes.0;
        if rows.len() > TILE || width > ARENA_BYTES {
            return Err(Error::Limit);
        }
        let out = self.scratch(width * rows.len() as u64)?;
        for (i, x) in rows.iter().enumerate() {
            if x.extent_bytes.0 != width {
                return Err(Error::InvalidConfig);
            }
            self.copy(x, row(&out, i, width)?)?;
        }
        assert_eq!(out.extent_bytes.0, width * rows.len() as u64);
        assert!(width > 0);
        Ok(out)
    }
    fn batch_inputs(&mut self, block: &mut Block, l: Layer) -> Result<[B; 3]> {
        let key = format!("blk.{}.loop_msg_query.weight", l.physical);
        let mut columns: [Vec<B>; 3] = Default::default();
        block.messages.clear();
        for h in &mut block.h {
            h.advance(l)?;
            let msg = if l.pass > 1 {
                Some(self.depth(&key, &h.previous, 4)?)
            } else {
                None
            };
            let inputs = self.sources(l, h, msg.as_ref())?;
            block.messages.push(msg);
            for (col, b) in columns.iter_mut().zip(inputs) {
                col.push(b)
            }
        }
        assert_eq!(block.messages.len(), block.h.len());
        assert_eq!(columns[0].len(), block.h.len());
        let query = self.stack(&columns[0])?;
        if !l.global && l.pass == 1 {
            return Ok([query.clone(), query.clone(), query]);
        }
        Ok([query, self.stack(&columns[1])?, self.stack(&columns[2])?])
    }
    fn projections(&mut self, l: Layer, n: u32, x: &[B; 3]) -> Result<Projections> {
        let mut project = |key: &str, i: usize| {
            self.project(&format!("blk.{}.attn_{key}", l.physical), &x[i], &x[i], n)
        };
        let extra = if l.global {
            Some((project("k_conv_proj", 1)?, project("v_conv_proj", 2)?))
        } else {
            None
        };
        Ok(Projections {
            q: project("q", 0)?,
            k: project("k", 1)?,
            v: project("v", 2)?,
            gate: project("gate", 0)?,
            rel: project("rel", 0)?,
            extra,
        })
    }
    fn attend_row(
        &mut self,
        l: Layer,
        cache: &KvCache,
        p: &Projections,
        x: &B,
        i: usize,
        prompt: bool,
    ) -> Result<B> {
        let key = format!("blk.{}", l.physical);
        let mut kv = |kind: u32, raw: &B| -> Result<B> {
            let extra = p
                .extra
                .as_ref()
                .map(|(k, v)| row(if kind == 0 { k } else { v }, i, 128))
                .transpose()?;
            let c = cache.convolve(self, l, kind, &row(raw, i, 4096)?, extra.as_ref())?;
            self.op(
                "k_rms",
                Args {
                    batch: 8,
                    width: 128,
                    tag: if kind == 0 { 3 } else { 1 },
                    ..one()
                },
                &[c, x.clone()],
            )
        };
        let k = kv(0, &p.k)?;
        let v = kv(1, &p.v)?;
        let mut clip = |axis: &str, width: u32, raw: &B| {
            let gain = self
                .model
                .tensor(&format!("{key}.attn_{axis}_clip.weight"))?;
            self.op(
                "k_rms",
                Args {
                    width,
                    batch: 24,
                    tag: 2,
                    flags: u32::from(l.global),
                    offset: cache.len(),
                    ..one()
                },
                &[row(raw, i, 96 * u64::from(width))?, gain],
            )
        };
        let q = clip("q", 128, &p.q)?;
        let rel = clip("rel", 16, &p.rel)?;
        let sink = self.quant(&format!("{key}.attn_sink_proj.weight"), x, x, 1)?;
        let bias = self.model.tensor(&format!("{key}.attn_rel_bias.weight"))?;
        let y = cache.attention(self, l, [q, rel, bias, sink, x.clone()], [k, v], prompt)?;
        self.op(
            "k_gate",
            Args {
                width: 3072,
                ..one()
            },
            &[y, row(&p.gate, i, 12288)?],
        )
    }
    fn batch_attention(&mut self, b: &mut Block, l: Layer, rows: &mut Rows<'_>) -> Result<B> {
        let n = u32::try_from(b.h.len())?;
        let x = self.batch_inputs(b, l)?;
        let projections = self.projections(l, n, &x)?;
        let prompt = matches!(rows, Rows::Prompt(_));
        let mut outputs = Vec::new();
        for i in 0..b.h.len() {
            let query = row(&x[0], i, E)?;
            outputs.push(rows.at(i, |cache| {
                self.attend_row(l, cache, &projections, &query, i, prompt)
            })?);
        }
        let gate = self.stack(&outputs)?;
        self.project(&format!("blk.{}.attn_output", l.physical), &gate, &gate, n)
    }
    fn expert_input(
        &mut self,
        l: Layer,
        cache: &KvCache,
        h: &mut History,
        msg: Option<&B>,
        wo: &B,
    ) -> Result<(B, B)> {
        let p = format!("blk.{}", l.physical);
        let attn = cache.convolve(self, l, 2, wo, None)?;
        if l.physical.is_multiple_of(6) {
            h.completed.push(h.current.clone());
            h.current = attn;
        } else {
            h.current = self.op(
                "k_sum",
                Args {
                    width: EMBEDDING,
                    ..one()
                },
                &[h.current.clone(), attn],
            )?;
        }
        let x = self.depth(&format!("{p}.ffn_res_query.weight"), &h.inputs(), 1)?;
        let x = self.control(&p, "ffn", 3, &x, msg)?;
        let x = self.norm(&x, &format!("{p}.ffn_norm.weight"))?;
        let logits = self.quant(&format!("{p}.ffn_gate_inp.weight"), &x, &x, 1)?;
        let bias = self.model.tensor(&format!("{p}.exp_probs_b.bias"))?;
        let ids = self.op("k_situ_moe_route", one(), &[logits, bias])?;
        let height = if self.model.manifest.weight_family == WeightFamily::Trellis {
            16
        } else {
            8
        };
        let copies = self.op("k_expand", Args { height, ..one() }, &[x])?;
        Ok((ids, copies))
    }
    fn batch_experts(
        &mut self,
        b: &mut Block,
        l: Layer,
        rows: &mut Rows<'_>,
        wo: &B,
    ) -> Result<()> {
        let p = format!("blk.{}", l.physical);
        let n = u32::try_from(b.h.len())? * ACTIVE_EXPERTS;
        let mut all = Vec::new();
        let mut ids = Vec::new();
        let mut routes = Vec::new();
        for (i, h) in b.h.iter_mut().enumerate() {
            let msg = b.messages[i].as_ref();
            let (route, x) = rows.at(i, |cache| {
                self.expert_input(l, cache, h, msg, &row(wo, i, E)?)
            })?;
            ids.push(region(&route, 0, 32)?);
            routes.push(route);
            all.push(x)
        }
        let indices = self.stack(&ids)?;
        let stacked = self.stack(&all)?;
        let gate = self.project(&format!("{p}.ffn_gate_up_exps"), &stacked, &indices, n)?;
        let mut active = vec![];
        for i in 0..b.h.len() {
            active.push(self.op("k_situ", one(), &[row(&gate, i, 8 * E)?])?)
        }
        let stacked = self.stack(&active)?;
        let down = self.project(&format!("{p}.ffn_down_exps"), &stacked, &indices, n)?;
        for (i, h) in b.h.iter_mut().enumerate() {
            let mix = self.op(
                "k_trellis_moe_comb_dec",
                one(),
                &[row(&down, i, 8 * E)?, routes[i].clone()],
            )?;
            let y = rows.at(i, |cache| cache.convolve(self, l, 3, &mix, None))?;
            h.current = self.op(
                "k_sum",
                Args {
                    width: EMBEDDING,
                    ..one()
                },
                &[h.current.clone(), y],
            )?;
        }
        assert_eq!(routes.len(), b.h.len());
        assert_eq!(active.len(), b.h.len());
        Ok(())
    }
    fn preserve(&mut self, block: &mut Block, bank: &B) -> Result<()> {
        for (i, h) in block.h.iter_mut().enumerate() {
            let states = h
                .completed
                .iter_mut()
                .chain([&mut h.current])
                .chain(&mut h.previous);
            for (j, x) in states.enumerate() {
                assert!((j as u64) < HISTORY_ROWS);
                let next = region(bank, (i as u64 * HISTORY_ROWS + j as u64) * E, E)?;
                self.copy(x, next.clone())?;
                *x = next;
            }
        }
        assert_eq!(block.h.len() as u64 * HISTORY_ROWS * E, bank.extent_bytes.0);
        Ok(())
    }
    pub(crate) fn tile(&mut self, mut rows: Rows<'_>, tokens: &[u32]) -> Result<Vec<History>> {
        if !(1..=TILE).contains(&tokens.len()) || tokens.iter().any(|id| *id >= VOCAB) {
            return Err(Error::InvalidConfig);
        }
        let n = tokens.len();
        let bank_bytes = HISTORY_ROWS * E * n as u64;
        let banks = [self.scratch(bank_bytes)?, self.scratch(bank_bytes)?];
        let mark = self.cursor;
        let embedding = match self.model.manifest.weight_family {
            WeightFamily::Trellis => self.trellis_embed(tokens)?,
            WeightFamily::BlockQuant => {
                let ids = self.upload(
                    &tokens
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<_>>(),
                )?;
                self.embed_many(&ids, u32::try_from(n)?)?
            }
        };
        let mut b = Block {
            h: vec![],
            messages: vec![],
        };
        for i in 0..n {
            let current = self.norm(&row(&embedding, i, E)?, "token_embd_norm.weight")?;
            b.h.push(History {
                completed: vec![],
                current,
                previous: vec![],
            });
        }
        for l in schedule() {
            let wo = self.batch_attention(&mut b, l, &mut rows)?;
            self.batch_experts(&mut b, l, &mut rows, &wo)?;
            // The serial encoder finishes reading the previous bank before
            // reusing it. Only CPU uploads and uniforms need a completion wait.
            self.preserve(&mut b, &banks[usize::from(l.execution) % 2])?;
            if !self.layer_fits(n) || u32::from(l.execution) + 1 == EXECUTIONS {
                self.flush()?;
            }
            self.cursor = mark;
        }
        assert_eq!(b.h.len(), n);
        assert!(self.cursor < ARENA_BYTES);
        Ok(b.h)
    }
    /// Materialize at most one causal tile. Never cross an allocation boundary.
    pub fn prefill(&mut self, kv: &mut KvCache, ids: &[u32]) -> Result<usize> {
        let available = usize::try_from(KV_GROW_STEP_TOKENS)?;
        let n = ids
            .len()
            .min(TILE)
            .min(available - kv.tokens.len() % available);
        if n == 0 || kv.len() + n as u64 > kv.config.max_context_tokens.0 {
            return Err(Error::Context);
        }
        if n == 1 || kv.slab.is_some() || kv.sparse.is_some() {
            self.prefill_token(kv, ids[0])?;
            return Ok(1);
        }
        kv.grow(self)?;
        self.tile(Rows::Prompt(kv), &ids[..n])?;
        self.cursor = 0;
        kv.tokens.extend_from_slice(&ids[..n]);
        assert!(n <= TILE);
        assert!(kv.len() <= kv.config.max_context_tokens.0);
        Ok(n)
    }
}
