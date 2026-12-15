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
const MAX_SEL_BYTES: u64 = 32 * (SPARSE_TOP_K_PAGES_MAX as u64 + 11);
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
    fn flags(&self) -> (bool, bool) {
        match self {
            Self::Prompt(kv) => (kv.sparse.is_some(), kv.slab.is_some()),
            Self::Decode(lanes) => (
                lanes.iter().any(|kv| kv.sparse.is_some()),
                lanes.iter().any(|kv| kv.slab.is_some()),
            ),
        }
    }
    fn collect_slabs(&self, w: &Weights) -> Result<()> {
        match self {
            Self::Prompt(kv) => {
                if let Some(s) = &kv.slab {
                    s.collect(w)?;
                }
                Ok(())
            }
            Self::Decode(lanes) => {
                for kv in lanes.iter() {
                    if let Some(s) = &kv.slab {
                        s.collect(w)?;
                    }
                }
                Ok(())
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
    sink: B,
    extra: Option<(B, B)>,
}
struct Block {
    h: Vec<History>,
    messages: Vec<Option<B>>,
    row_selections: Vec<[Option<B>; 8]>,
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
        let lw = self.model.layer_weights(l.physical)?;
        let mut columns: [Vec<B>; 3] = Default::default();
        block.messages.clear();
        for h in &mut block.h {
            h.advance(l)?;
            let msg = if l.pass > 1 {
                let query = lw.loop_msg_query.as_ref().ok_or(Error::Missing)?;
                Some(self.depth_binding(query, &h.previous, 4)?)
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
        let lw = self.model.layer_weights(l.physical)?;
        let mut project = |w: &Option<ProjWeight>, i: usize| {
            self.project_resolved(w.as_ref().ok_or(Error::Missing)?, &x[i], &x[i], n)
        };
        let extra = if l.global {
            Some((
                project(&lw.attn_k_conv_proj, 1)?,
                project(&lw.attn_v_conv_proj, 2)?,
            ))
        } else {
            None
        };
        let raw_q = project(&lw.attn_q, 0)?;
        let raw_rel = project(&lw.attn_rel, 0)?;
        let k = project(&lw.attn_k, 1)?;
        let v = project(&lw.attn_v, 2)?;
        let gate = project(&lw.attn_gate, 0)?;
        let (q, rel) = if !l.global {
            let q_gain = lw.attn_q_clip.as_ref().ok_or(Error::Missing)?.clone();
            let rel_gain = lw.attn_rel_clip.as_ref().ok_or(Error::Missing)?.clone();
            let q_clipped = self.op(
                "k_rms",
                Args {
                    width: 128,
                    batch: 24 * n,
                    parts: 24,
                    tag: 2,
                    flags: 0,
                    ..one()
                },
                &[raw_q, q_gain],
            )?;
            let rel_clipped = self.op(
                "k_rms",
                Args {
                    width: 16,
                    batch: 24 * n,
                    parts: 24,
                    tag: 2,
                    flags: 0,
                    ..one()
                },
                &[raw_rel, rel_gain],
            )?;
            (q_clipped, rel_clipped)
        } else {
            (raw_q, raw_rel)
        };
        let sink = self.quant_resolved(
            lw.attn_sink_proj.as_ref().ok_or(Error::Missing)?,
            &x[0],
            &x[0],
            n,
        )?;
        Ok(Projections {
            q,
            k,
            v,
            gate,
            rel,
            sink,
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
        let lw = self.model.layer_weights(l.physical)?;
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
        let (q, rel) = if l.global {
            let q_gain = lw.attn_q_clip.as_ref().ok_or(Error::Missing)?.clone();
            let rel_gain = lw.attn_rel_clip.as_ref().ok_or(Error::Missing)?.clone();
            let q = self.op(
                "k_rms",
                Args {
                    width: 128,
                    batch: 24,
                    tag: 2,
                    flags: 1,
                    offset: cache.len(),
                    ..one()
                },
                &[row(&p.q, i, 96 * 128)?, q_gain],
            )?;
            let rel = self.op(
                "k_rms",
                Args {
                    width: 16,
                    batch: 24,
                    tag: 2,
                    flags: 1,
                    offset: cache.len(),
                    ..one()
                },
                &[row(&p.rel, i, 96 * 16)?, rel_gain],
            )?;
            (q, rel)
        } else {
            (row(&p.q, i, 96 * 128)?, row(&p.rel, i, 96 * 16)?)
        };
        let sink = row(&p.sink, i, 96)?;
        let bias = lw.attn_rel_bias.as_ref().ok_or(Error::Missing)?.clone();
        cache.attention(self, l, [q, rel, bias, sink, x.clone()], [k, v], prompt)
    }
    fn batch_attention(
        &mut self,
        b: &mut Block,
        l: Layer,
        rows: &mut Rows<'_>,
        sel_bank: Option<&B>,
        mark: u64,
    ) -> Result<B> {
        let lw = self.model.layer_weights(l.physical)?;
        let n = u32::try_from(b.h.len())?;
        let x = self.batch_inputs(b, l)?;
        let projections = self.projections(l, n, &x)?;
        let prompt = matches!(rows, Rows::Prompt(_));
        let mut outputs = Vec::with_capacity(b.h.len());
        for i in 0..b.h.len() {
            let query = row(&x[0], i, E)?;
            if l.global && sel_bank.is_some() {
                self.selections = b.row_selections[i].clone();
            }
            outputs.push(rows.at(i, |cache| {
                self.attend_row(l, cache, &projections, &query, i, prompt)
            })?);
            if l.global
                && let Some(bank) = sel_bank
            {
                for slot in 0..GLOBAL_SLOTS as usize {
                    if let Some(sel) = self.selections[slot].clone()
                        && sel.offset_bytes.0 >= mark
                    {
                        let dst = region(
                            bank,
                            (i as u64 * u64::from(GLOBAL_SLOTS) + slot as u64) * MAX_SEL_BYTES,
                            sel.extent_bytes.0,
                        )?;
                        self.copy(&sel, dst.clone())?;
                        b.row_selections[i][slot] = Some(dst);
                    }
                }
            }
        }
        if l.global && sel_bank.is_some() {
            self.selections = Default::default();
        }
        let stacked_y = self.stack(&outputs)?;
        let gated = self.op(
            "k_gate",
            Args {
                width: 3072,
                batch: n,
                ..one()
            },
            &[stacked_y, projections.gate],
        )?;
        self.project_resolved(
            lw.attn_output.as_ref().ok_or(Error::Missing)?,
            &gated,
            &gated,
            n,
        )
    }
    fn batch_experts(
        &mut self,
        b: &mut Block,
        l: Layer,
        rows: &mut Rows<'_>,
        wo: &B,
    ) -> Result<()> {
        let lw = self.model.layer_weights(l.physical)?;
        let count = u32::try_from(b.h.len())?;
        let n = count * ACTIVE_EXPERTS;
        let ffn_res = lw.ffn_res_query.as_ref().ok_or(Error::Missing)?;
        let mut ffn_inputs = Vec::with_capacity(b.h.len());
        for (i, h) in b.h.iter_mut().enumerate() {
            let msg = b.messages[i].as_ref();
            let attn = rows.at(i, |cache| cache.convolve(self, l, 2, &row(wo, i, E)?, None))?;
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
            let x = self.depth_binding(ffn_res, &h.inputs(), 1)?;
            let x = self.control_resolved(l.physical, 3, 3, &x, msg)?;
            ffn_inputs.push(x);
        }
        let x_raw = self.stack(&ffn_inputs)?;
        let ffn_norm = lw.ffn_norm.as_ref().ok_or(Error::Missing)?.clone();
        let x_norm = self.op(
            "k_rms",
            Args {
                width: EMBEDDING,
                batch: count,
                parts: 1,
                ..one()
            },
            &[x_raw, ffn_norm],
        )?;
        let logits = self.quant_resolved(
            lw.ffn_gate_inp.as_ref().ok_or(Error::Missing)?,
            &x_norm,
            &x_norm,
            count,
        )?;
        let bias = lw.exp_probs_b.as_ref().ok_or(Error::Missing)?.clone();
        let routes = self.op(
            "k_situ_moe_route",
            Args {
                batch: count,
                ..one()
            },
            &[logits, bias],
        )?;
        let height = if self.model.manifest.weight_family == WeightFamily::Trellis {
            16
        } else {
            8
        };
        let stacked = self.op(
            "k_expand",
            Args {
                height,
                batch: count,
                ..one()
            },
            &[x_norm],
        )?;
        let mut ids = Vec::with_capacity(b.h.len());
        for i in 0..b.h.len() {
            ids.push(region(&routes, i as u64 * 64, 32)?);
        }
        let indices = self.stack(&ids)?;
        let gate = self.project_resolved(
            lw.ffn_gate_up_exps.as_ref().ok_or(Error::Missing)?,
            &stacked,
            &indices,
            n,
        )?;
        let active = self.op(
            "k_situ",
            Args {
                batch: count,
                ..one()
            },
            &[gate],
        )?;
        let down = self.project_resolved(
            lw.ffn_down_exps.as_ref().ok_or(Error::Missing)?,
            &active,
            &indices,
            n,
        )?;
        let mixed = self.op(
            "k_trellis_moe_comb_dec",
            Args {
                batch: count,
                ..one()
            },
            &[down, routes],
        )?;
        for (i, h) in b.h.iter_mut().enumerate() {
            let y = rows.at(i, |cache| {
                cache.convolve(self, l, 3, &row(&mixed, i, E)?, None)
            })?;
            h.current = self.op(
                "k_sum",
                Args {
                    width: EMBEDDING,
                    ..one()
                },
                &[h.current.clone(), y],
            )?;
        }
        assert_eq!(ids.len(), b.h.len());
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
    pub(crate) fn tile(&mut self, rows: Rows<'_>, tokens: &[u32]) -> Result<Vec<History>> {
        match self.tile_inner(rows, tokens) {
            Ok(histories) => Ok(histories),
            Err(err) => {
                self.abort_recording();
                Err(err)
            }
        }
    }
    fn tile_inner(&mut self, mut rows: Rows<'_>, tokens: &[u32]) -> Result<Vec<History>> {
        if !(1..=TILE).contains(&tokens.len()) || tokens.iter().any(|id| *id >= VOCAB) {
            return Err(Error::InvalidConfig);
        }
        let n = tokens.len();
        let (has_sparse, has_slab) = rows.flags();
        let bank_bytes = HISTORY_ROWS * E * n as u64;
        let banks = [self.scratch(bank_bytes)?, self.scratch(bank_bytes)?];
        let sel_bank = has_sparse
            .then(|| self.scratch(n as u64 * u64::from(GLOBAL_SLOTS) * MAX_SEL_BYTES))
            .transpose()?;
        let mark = self.cursor;
        let embedding = match self.model.manifest.weight_family {
            WeightFamily::Trellis => self.trellis_embed(tokens)?,
            WeightFamily::BlockQuant => {
                let ids = self.upload_u32s(tokens)?;
                self.embed_many(&ids, u32::try_from(n)?)?
            }
        };
        let emb_norm = self
            .model
            .resolved
            .token_embd_norm
            .as_ref()
            .ok_or(Error::Missing)?
            .clone();
        let normed = self.op(
            "k_rms",
            Args {
                width: EMBEDDING,
                batch: u32::try_from(n)?,
                parts: 1,
                ..one()
            },
            &[embedding, emb_norm],
        )?;
        let mut b = Block {
            h: Vec::with_capacity(n),
            messages: Vec::with_capacity(n),
            row_selections: vec![Default::default(); n],
        };
        for i in 0..n {
            b.h.push(History {
                completed: vec![],
                current: row(&normed, i, E)?,
                previous: vec![],
            });
        }
        for l in schedule() {
            let wo = self.batch_attention(&mut b, l, &mut rows, sel_bank.as_ref(), mark)?;
            self.batch_experts(&mut b, l, &mut rows, &wo)?;
            // The serial encoder finishes reading the previous bank before
            // reusing it. Only CPU uploads and uniforms need a completion wait.
            self.preserve(&mut b, &banks[usize::from(l.execution) % 2])?;
            let need_flush = !self.layer_fits(n)
                || u32::from(l.execution) + 1 == EXECUTIONS
                || (has_slab && l.global);
            if need_flush {
                self.flush()?;
                if has_slab && l.global {
                    rows.collect_slabs(self.model)?;
                }
            }
            self.cursor = mark;
        }
        assert_eq!(b.h.len(), n);
        assert!(self.cursor < ARENA_BYTES);
        Ok(b.h)
    }
    /// Materialize at most one causal tile. Never cross an allocation or page boundary.
    pub fn prefill(&mut self, kv: &mut KvCache, ids: &[u32]) -> Result<usize> {
        let available = usize::try_from(KV_GROW_STEP_TOKENS)?;
        let mut n = ids
            .len()
            .min(TILE)
            .min(available - kv.tokens.len() % available);
        if kv.sparse.is_some() || kv.slab.is_some() {
            let page = usize::try_from(SPARSE_PAGE_TOKENS)?;
            let page_rem = page - usize::try_from(kv.len() % SPARSE_PAGE_TOKENS)?;
            n = n.min(page_rem);
        }
        if n == 0 || kv.len() + n as u64 > kv.config.max_context_tokens.0 {
            return Err(Error::Context);
        }
        if n == 1 {
            self.prefill_token(kv, ids[0])?;
            return Ok(1);
        }
        if let Err(err) = kv.grow(self) {
            self.abort_recording();
            return Err(err);
        }
        self.tile(Rows::Prompt(kv), &ids[..n])?;
        self.cursor = 0;
        kv.tokens.extend_from_slice(&ids[..n]);
        assert!(n <= TILE);
        assert!(kv.len() <= kv.config.max_context_tokens.0);
        Ok(n)
    }
}
