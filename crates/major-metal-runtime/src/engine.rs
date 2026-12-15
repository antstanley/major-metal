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
    pub(crate) fn depth(&mut self, key: &str, inputs: &[B], heads: u32) -> Result<B> {
        if inputs.is_empty() || inputs.len() > 5 {
            return Err(Error::InvalidConfig);
        }
        let mut bindings = vec![self.model.tensor(key)?];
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
    pub(crate) fn norm(&mut self, input: &B, key: &str) -> Result<B> {
        self.op(
            "k_rms",
            Args {
                width: EMBEDDING,
                ..args()
            },
            &[input.clone(), self.model.tensor(key)?],
        )
    }
    pub(crate) fn control(
        &mut self,
        prefix: &str,
        axis: &str,
        index: u64,
        x: &B,
        message: Option<&B>,
    ) -> Result<B> {
        let Some(bank) = message else {
            return Ok(x.clone());
        };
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
        let key = |slot: &str| format!("{prefix}.loop_{axis}_ctrl_{slot}.weight");
        let low = self.quant(&key("down"), &norm, x, 1)?;
        let forget = self.quant(&key("forget"), &low, x, 1)?;
        let gain = self.quant(&key("gain"), &low, x, 1)?;
        self.op("k_loop_ctrl", args(), &[x.clone(), m, forget, gain])
    }
    pub(crate) fn sources(&mut self, l: Layer, h: &History, msg: Option<&B>) -> Result<[B; 3]> {
        let key = format!("blk.{}", l.physical);
        let x = if l.physical == 0 {
            h.current.clone()
        } else {
            self.depth(
                &format!("{key}.attn_res_query.weight"),
                &h.inputs(),
                if l.global { 3 } else { 1 },
            )?
        };
        let mut source = |axis: &str, i: u64| -> Result<B> {
            let row = region(&x, if l.global { i * E_BYTES } else { 0 }, E_BYTES)?;
            let input = self.control(&key, axis, i, &row, msg)?;
            let norm = if l.global {
                format!("{key}.attn_{axis}_inp_norm.weight")
            } else {
                format!("{key}.attn_norm.weight")
            };
            self.norm(&input, &norm)
        };
        let q = source("q", 0)?;
        if !l.global && msg.is_none() {
            // On the first pass, sliding-window Q, K and V share a single norm.
            return Ok([q.clone(), q.clone(), q]);
        }
        Ok([q, source("k", 1)?, source("v", 2)?])
    }
    fn key_value(&mut self, layer: Layer, cache: &KvCache, axis: &str, x: &B) -> Result<B> {
        let name = format!("blk.{}.attn_{axis}", layer.physical);
        let raw = self.project(&name, x, x, 1)?;
        let extra = if layer.global {
            Some(self.project(&format!("{name}_conv_proj"), x, x, 1)?)
        } else {
            None
        };
        let conv = cache.convolve(self, layer, u32::from(axis == "v"), &raw, extra.as_ref())?;
        let tag = if axis == "k" { 3 } else { 1 };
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
        let prefix = format!("blk.{}", l.physical);
        let k = self.key_value(l, cache, "k", &k_in)?;
        let v = self.key_value(l, cache, "v", &v_in)?;
        let mut project = |axis: &str, width: u32| {
            let stem = format!("{prefix}.attn_{axis}");
            let y = self.project(&stem, &x, &x, 1)?;
            let gain = self.model.tensor(&format!("{stem}_clip.weight"))?;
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
                &[y, gain],
            )
        };
        let q = project("q", 128)?;
        let r = project("rel", 16)?;
        let sink = self.quant(&format!("{prefix}.attn_sink_proj.weight"), &x, &x, 1)?;
        let bias = self
            .model
            .tensor(&format!("{prefix}.attn_rel_bias.weight"))?;
        let result = cache.attention(self, l, [q, r, bias, sink, x.clone()], [k, v], prefill)?;
        let gate = self.project(&format!("{prefix}.attn_gate"), &x, &x, 1)?;
        let out = self.op(
            "k_gate",
            Args {
                width: 3072,
                ..args()
            },
            &[result, gate],
        )?;
        let wo = self.project(&format!("{prefix}.attn_output"), &out, &x, 1)?;
        cache.convolve(self, l, 2, &wo, None)
    }
    fn experts(&mut self, l: Layer, cache: &KvCache, x: &B) -> Result<B> {
        let p = format!("blk.{}", l.physical);
        let logits = self.quant(&format!("{p}.ffn_gate_inp.weight"), x, x, 1)?;
        let bias = self.model.tensor(&format!("{p}.exp_probs_b.bias"))?;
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
        let gate = self.project(&format!("{p}.ffn_gate_up_exps"), &copies, &ids, 8)?;
        let activated = self.op("k_situ", args(), &[gate])?;
        let down = self.project(&format!("{p}.ffn_down_exps"), &activated, &ids, 8)?;
        let mixed = self.op("k_trellis_moe_comb_dec", args(), &[down, ids])?;
        cache.convolve(self, l, 3, &mixed, None)
    }
    fn layer(&mut self, l: Layer, h: &mut History, cache: &KvCache, prefill: bool) -> Result<()> {
        h.advance(l)?;
        let p = format!("blk.{}", l.physical);
        let msg = if l.pass > 1 {
            Some(self.depth(&format!("{p}.loop_msg_query.weight"), &h.previous, 4)?)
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
        let x = self.depth(&format!("{p}.ffn_res_query.weight"), &h.inputs(), 1)?;
        let x = self.control(&p, "ffn", 3, &x, msg.as_ref())?;
        let x = self.norm(&x, &format!("{p}.ffn_norm.weight"))?;
        let y = self.experts(l, cache, &x)?;
        h.current = self.op("k_sum", add, &[h.current.clone(), y])?;
        assert!(h.completed.len() <= 4);
        assert_eq!(h.current.extent_bytes.0, E_BYTES);
        Ok(())
    }
    pub(crate) fn head(&mut self, h: &History) -> Result<B> {
        let x = self.depth("output_res_query.weight", &h.inputs(), 1)?;
        let x = self.norm(&x, "output_norm.weight")?;
        match self.model.manifest.weight_family {
            WeightFamily::BlockQuant => {
                let y = self.quant("output.weight", &x, &x, 1)?;
                self.op("k_softcap", args(), &[y])
            }
            WeightFamily::Trellis => {
                let mut parts = Vec::new();
                for i in 0..3 {
                    parts.push(self.trellis("output", &x, &x, 1, Some(i))?);
                }
                let dense = self.model.tensor("output.trellis_dense")?;
                parts.push(self.op("k_trellis_head_dense", args(), &[x, dense])?);
                parts.push(self.model.tensor("output.trellis_rs")?);
                parts.push(self.model.tensor("output.trellis_idx")?);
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
        let current = self.norm(&embedding, "token_embd_norm.weight")?;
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
        self.record(cache, id, true, 0.)?;
        self.flush()?;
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
        let (history, second) = self.record(cache, id, prefill, 0.)?;
        let logits = self.head(&history)?;
        let token = self.greedy(logits)?;
        cache.tokens.push(id);
        assert!(second.is_none());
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
        let (history, second) = self.record(cache, id, prefill, omega)?;
        let out = self.head(&history)?;
        self.flush()?;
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
