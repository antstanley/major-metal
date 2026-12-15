use crate::{
    kv_cache::{B, region},
    *,
};
use major_metal_core::{abi::Args, limits::*, *};

const E_BYTES: u64 = 4 * EMBEDDING as u64;
fn args() -> Args {
    Args {
        batch: 1,
        ..Args::default()
    }
}

pub(crate) struct History {
    pub(crate) completed: Vec<B>,
    pub(crate) current: B,
    pub(crate) previous: Vec<B>,
}
impl History {
    pub(crate) fn advance(&mut self, layer: Layer) -> Result<()> {
        if layer.physical == 6 && layer.pass > 1 {
            if self.completed.len() != 3 {
                return Err(Error::InvalidConfig);
            }
            self.previous = vec![self.completed[2].clone(), self.current.clone()];
            self.current = self.completed[1].clone();
            self.completed.truncate(1);
        }
        assert!(self.completed.len() <= 4);
        assert!(self.previous.len() <= 2);
        Ok(())
    }
    pub(crate) fn inputs(&self) -> Vec<B> {
        let mut v = self.completed.clone();
        v.push(self.current.clone());
        v
    }
}

impl Commands<'_> {
    pub(crate) fn depth_binding(&mut self, weight: &B, inputs: &[B], heads: u32) -> Result<B> {
        if inputs.is_empty() || inputs.len() > 5 {
            return Err(Error::InvalidConfig);
        }
        let mut bindings = Vec::with_capacity(6);
        bindings.push(weight.clone());
        bindings.extend_from_slice(inputs);
        bindings.resize(6, inputs[0].clone());
        self.op(
            "k_depth_mix",
            Args {
                width: u32::try_from(inputs.len())?,
                batch: heads,
                ..args()
            },
            &bindings,
        )
    }
    pub(crate) fn norm_binding(&mut self, input: &B, weight: &B) -> Result<B> {
        self.op(
            "k_rms",
            Args {
                width: EMBEDDING,
                ..args()
            },
            &[input.clone(), weight.clone()],
        )
    }
    pub(crate) fn control_resolved(
        &mut self,
        physical: u8,
        axis: usize,
        index: u64,
        x: &B,
        message: Option<&B>,
    ) -> Result<B> {
        let Some(bank) = message else {
            return Ok(x.clone());
        };
        let lw = self.model.layer_weights(physical)?;
        let ctrl = &lw.loop_ctrl[axis];
        let down = ctrl[0].as_ref().ok_or(Error::Missing)?;
        let forget_w = ctrl[1].as_ref().ok_or(Error::Missing)?;
        let gain_w = ctrl[2].as_ref().ok_or(Error::Missing)?;
        let m = region(bank, index * E_BYTES, E_BYTES)?;
        let joined = self.op("k_concat", args(), &[x.clone(), m.clone()])?;
        let norm = self.op(
            "k_rms",
            Args {
                batch: 2,
                width: EMBEDDING,
                tag: 1,
                ..args()
            },
            &[joined, x.clone()],
        )?;
        let low = self.quant_resolved(down, &norm, x, 1)?;
        let forget = self.quant_resolved(forget_w, &low, x, 1)?;
        let gain = self.quant_resolved(gain_w, &low, x, 1)?;
        self.op("k_loop_ctrl", args(), &[x.clone(), m, forget, gain])
    }
    pub(crate) fn sources(&mut self, l: Layer, h: &History, msg: Option<&B>) -> Result<[B; 3]> {
        let lw = self.model.layer_weights(l.physical)?;
        let x = if l.physical == 0 {
            h.current.clone()
        } else {
            let query = lw.attn_res_query.as_ref().ok_or(Error::Missing)?;
            self.depth_binding(query, &h.inputs(), if l.global { 3 } else { 1 })?
        };
        let mut source = |axis: usize| -> Result<B> {
            let row = region(
                &x,
                if l.global { axis as u64 * E_BYTES } else { 0 },
                E_BYTES,
            )?;
            let input = self.control_resolved(l.physical, axis, axis as u64, &row, msg)?;
            let norm = if l.global {
                lw.attn_inp_norm[axis].as_ref().ok_or(Error::Missing)?
            } else {
                lw.attn_norm.as_ref().ok_or(Error::Missing)?
            };
            self.norm_binding(&input, norm)
        };
        let q = source(0)?;
        if !l.global && msg.is_none() {
            // On the first pass, sliding-window Q, K and V share a single norm.
            return Ok([q.clone(), q.clone(), q]);
        }
        Ok([q, source(1)?, source(2)?])
    }
    fn key_value(&mut self, layer: Layer, cache: &KvCache, is_v: bool, x: &B) -> Result<B> {
        let lw = self.model.layer_weights(layer.physical)?;
        let proj = if is_v {
            lw.attn_v.as_ref()
        } else {
            lw.attn_k.as_ref()
        }
        .ok_or(Error::Missing)?;
        let raw = self.project_resolved(proj, x, x, 1)?;
        let extra = if layer.global {
            let conv_proj = if is_v {
                lw.attn_v_conv_proj.as_ref()
            } else {
                lw.attn_k_conv_proj.as_ref()
            }
            .ok_or(Error::Missing)?;
            Some(self.project_resolved(conv_proj, x, x, 1)?)
        } else {
            None
        };
        let conv = cache.convolve(self, layer, u32::from(is_v), &raw, extra.as_ref())?;
        let tag = if is_v { 1 } else { 3 };
        self.op(
            "k_rms",
            Args {
                width: 128,
                batch: 8,
                tag,
                ..args()
            },
            &[conv, x.clone()],
        )
    }
    fn attend(&mut self, l: Layer, cache: &KvCache, input: [B; 3], prefill: bool) -> Result<B> {
        let [x, k_in, v_in] = input;
        let lw = self.model.layer_weights(l.physical)?;
        let k = self.key_value(l, cache, false, &k_in)?;
        let v = self.key_value(l, cache, true, &v_in)?;
        let mut project = |proj: &ProjWeight, gain: &B, width: u32| {
            let y = self.project_resolved(proj, &x, &x, 1)?;
            self.op(
                "k_rms",
                Args {
                    batch: 24,
                    width,
                    tag: 2,
                    flags: u32::from(l.global),
                    offset: cache.len(),
                    ..args()
                },
                &[y, gain.clone()],
            )
        };
        let q = project(
            lw.attn_q.as_ref().ok_or(Error::Missing)?,
            lw.attn_q_clip.as_ref().ok_or(Error::Missing)?,
            128,
        )?;
        let r = project(
            lw.attn_rel.as_ref().ok_or(Error::Missing)?,
            lw.attn_rel_clip.as_ref().ok_or(Error::Missing)?,
            16,
        )?;
        let sink =
            self.quant_resolved(lw.attn_sink_proj.as_ref().ok_or(Error::Missing)?, &x, &x, 1)?;
        let bias = lw.attn_rel_bias.as_ref().ok_or(Error::Missing)?.clone();
        let result = cache.attention(self, l, [q, r, bias, sink, x.clone()], [k, v], prefill)?;
        let gate =
            self.project_resolved(lw.attn_gate.as_ref().ok_or(Error::Missing)?, &x, &x, 1)?;
        let out = self.op(
            "k_gate",
            Args {
                width: 3072,
                ..args()
            },
            &[result, gate],
        )?;
        let wo =
            self.project_resolved(lw.attn_output.as_ref().ok_or(Error::Missing)?, &out, &x, 1)?;
        cache.convolve(self, l, 2, &wo, None)
    }
    fn experts(&mut self, l: Layer, cache: &KvCache, x: &B) -> Result<B> {
        let lw = self.model.layer_weights(l.physical)?;
        let logits =
            self.quant_resolved(lw.ffn_gate_inp.as_ref().ok_or(Error::Missing)?, x, x, 1)?;
        let bias = lw.exp_probs_b.as_ref().ok_or(Error::Missing)?.clone();
        let ids = self.op("k_situ_moe_route", args(), &[logits, bias])?;
        let height = if self.model.manifest.weight_family == WeightFamily::Trellis {
            16
        } else {
            8
        };
        let copies = self.op(
            "k_expand",
            Args { height, ..args() },
            std::slice::from_ref(x),
        )?;
        let gate = self.project_resolved(
            lw.ffn_gate_up_exps.as_ref().ok_or(Error::Missing)?,
            &copies,
            &ids,
            8,
        )?;
        let activated = self.op("k_situ", args(), &[gate])?;
        let down = self.project_resolved(
            lw.ffn_down_exps.as_ref().ok_or(Error::Missing)?,
            &activated,
            &ids,
            8,
        )?;
        let mixed = self.op("k_trellis_moe_comb_dec", args(), &[down, ids])?;
        cache.convolve(self, l, 3, &mixed, None)
    }
    fn layer(&mut self, l: Layer, h: &mut History, cache: &KvCache, prefill: bool) -> Result<()> {
        h.advance(l)?;
        let lw = self.model.layer_weights(l.physical)?;
        let msg = if l.pass > 1 {
            let query = lw.loop_msg_query.as_ref().ok_or(Error::Missing)?;
            Some(self.depth_binding(query, &h.previous, 4)?)
        } else {
            None
        };
        let inputs = self.sources(l, h, msg.as_ref())?;
        let attn = self.attend(l, cache, inputs, prefill)?;
        let add = Args {
            width: EMBEDDING,
            ..args()
        };
        if l.physical.is_multiple_of(6) {
            h.completed.push(h.current.clone());
            h.current = attn;
        } else {
            h.current = self.op("k_sum", add, &[h.current.clone(), attn])?;
        }
        let x = self.depth_binding(
            lw.ffn_res_query.as_ref().ok_or(Error::Missing)?,
            &h.inputs(),
            1,
        )?;
        let x = self.control_resolved(l.physical, 3, 3, &x, msg.as_ref())?;
        let x = self.norm_binding(&x, lw.ffn_norm.as_ref().ok_or(Error::Missing)?)?;
        let y = self.experts(l, cache, &x)?;
        h.current = self.op("k_sum", add, &[h.current.clone(), y])?;
        assert!(h.completed.len() <= 4);
        assert_eq!(h.current.extent_bytes.0, E_BYTES);
        Ok(())
    }
    pub(crate) fn head(&mut self, h: &History) -> Result<B> {
        let res = &self.model.resolved;
        let x = self.depth_binding(
            res.output_res_query.as_ref().ok_or(Error::Missing)?,
            &h.inputs(),
            1,
        )?;
        let x = self.norm_binding(&x, res.output_norm.as_ref().ok_or(Error::Missing)?)?;
        match self.model.manifest.weight_family {
            WeightFamily::BlockQuant => {
                let y = self.quant_resolved(
                    res.output_quant.as_ref().ok_or(Error::Missing)?,
                    &x,
                    &x,
                    1,
                )?;
                self.op("k_softcap", args(), &[y])
            }
            WeightFamily::Trellis => {
                let mut parts = Vec::with_capacity(6);
                for g in &res.output_trellis_groups {
                    let w = g.as_ref().ok_or(Error::Missing)?;
                    parts.push(self.trellis_resolved(w, &x, &x, 1)?);
                }
                let head = res.output_trellis_head.as_ref().ok_or(Error::Missing)?;
                parts.push(self.op("k_trellis_head_dense", args(), &[x, head[0].clone()])?);
                parts.push(head[1].clone());
                parts.push(head[2].clone());
                self.op("k_trellis_head_gather", args(), &parts)
            }
        }
    }
    fn record(
        &mut self,
        cache: &mut KvCache,
        id: u32,
        prefill: bool,
        omega: f32,
    ) -> Result<(History, Option<B>)> {
        if id >= VOCAB || !(0.0..=2.).contains(&omega) {
            return Err(Error::InvalidConfig);
        }
        cache.grow(self)?;
        let embedding = match self.model.manifest.weight_family {
            WeightFamily::Trellis => self.trellis_embed(&[id])?,
            WeightFamily::BlockQuant => {
                let token = self.upload(&id.to_le_bytes())?;
                self.embed(&token)?
            }
        };
        let emb_norm = self
            .model
            .resolved
            .token_embd_norm
            .as_ref()
            .ok_or(Error::Missing)?;
        let current = self.norm_binding(&embedding, emb_norm)?;
        let mut history = History {
            completed: vec![],
            current,
            previous: vec![],
        };
        let mut second = None;
        for layer in schedule() {
            self.layer(layer, &mut history, cache, prefill)?;
            if omega > 0. && layer.physical == 17 && layer.pass == 2 {
                second = Some(self.head(&history)?);
            }
        }
        Ok((history, second))
    }
    /// A prompt interior row needs its KV and convolution state only.
    pub fn prefill_token(&mut self, cache: &mut KvCache, id: u32) -> Result<()> {
        let step = (|| -> Result<()> {
            self.record(cache, id, true, 0.)?;
            self.flush()?;
            Ok(())
        })();
        if let Err(err) = step {
            self.abort_recording();
            return Err(err);
        }
        cache.tokens.push(id);
        assert_eq!(cache.tokens.last(), Some(&id));
        assert!(cache.len() <= cache.config.max_context_tokens.0);
        Ok(())
    }
    pub(crate) fn next_token(
        &mut self,
        cache: &mut KvCache,
        id: u32,
        prefill: bool,
        sampler: &mut Sampler,
    ) -> Result<u32> {
        let params = sampler.params();
        if params.temperature > 0. || params.loopcd_omega > 0. {
            return sampler.sample(&self.forward(cache, id, prefill, params.loopcd_omega)?);
        }
        let step = (|| -> Result<u32> {
            let (history, second) = self.record(cache, id, prefill, 0.)?;
            assert!(second.is_none());
            let logits = self.head(&history)?;
            self.greedy(logits)
        })();
        let token = match step {
            Ok(token) => token,
            Err(err) => {
                self.abort_recording();
                return Err(err);
            }
        };
        cache.tokens.push(id);
        assert!(token < VOCAB);
        Ok(token)
    }
    /// Materialize one token. If a device command fails, discard the lane before reuse.
    pub fn forward(
        &mut self,
        cache: &mut KvCache,
        id: u32,
        prefill: bool,
        omega: f32,
    ) -> Result<Vec<f32>> {
        let step = (|| -> Result<(B, Option<B>)> {
            let (history, second) = self.record(cache, id, prefill, omega)?;
            let out = self.head(&history)?;
            self.flush()?;
            Ok((out, second))
        })();
        let (out, second) = match step {
            Ok(pair) => pair,
            Err(err) => {
                self.abort_recording();
                return Err(err);
            }
        };
        let mut values = self.read(&out)?;
        if let Some(b) = second {
            contrast(&mut values, &self.read(&b)?, omega)?;
        }
        cache.tokens.push(id);
        assert_eq!(values.len(), VOCAB as usize);
        assert!(cache.len() <= cache.config.max_context_tokens.0);
        Ok(values)
    }
}
