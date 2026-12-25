use crate::{Commands, Error, ProjWeight, QuantWeight, Result, Weights};
use major_metal_core::{WeightFamily, abi::Args, limits::*, ports::BufferBinding};

impl Weights {
    pub(crate) fn resolve_quant(&self, name: &str) -> Result<QuantWeight> {
        let (_, t, _) = self.locate(name)?;
        let (w, h, experts) = match t.dims[..] {
            [w, h] => (w, h, 1),
            [w, h, e] => (w, h, e),
            _ => return Err(Error::InvalidConfig),
        };
        Ok(QuantWeight {
            binding: self.tensor(name)?,
            width: u32::try_from(w)?,
            height: u32::try_from(h)?,
            experts: u32::try_from(experts)?,
            tag: t.tag,
            length: major_metal_format::row_bytes(t.tag, w)?,
            is_output: name == "output.weight",
        })
    }
}

impl Commands<'_> {
    pub(crate) fn embed(&mut self, ids: &BufferBinding) -> Result<BufferBinding> {
        self.embed_many(ids, 1)
    }
    pub(crate) fn embed_many(&mut self, ids: &BufferBinding, batch: u32) -> Result<BufferBinding> {
        let w = match &self.model.resolved.token_embd_quant {
            Some(q) => q,
            None => {
                let q = self.model.resolve_quant("token_embd.weight")?;
                return self.embed_resolved(&q, ids, batch);
            }
        };
        self.embed_resolved(w, ids, batch)
    }
    fn embed_resolved(
        &mut self,
        w: &QuantWeight,
        ids: &BufferBinding,
        batch: u32,
    ) -> Result<BufferBinding> {
        let args = Args {
            width: EMBEDDING,
            height: PADDED_VOCAB,
            tag: w.tag,
            batch,
            experts: 1,
            length: w.length,
            ..Args::default()
        };
        self.op("k_q4k_embed", args, &[ids.clone(), w.binding.clone()])
    }
    pub(crate) fn quant_resolved(
        &mut self,
        w: &QuantWeight,
        x: &BufferBinding,
        ids: &BufferBinding,
        batch: u32,
    ) -> Result<BufferBinding> {
        let args = Args {
            width: w.width,
            height: w.height,
            batch,
            parts: 1,
            tag: w.tag,
            experts: w.experts,
            length: w.length,
            ..Args::default()
        };
        // The half-precision tile would make batched FV51 rows differ from scalar rows.
        let tiled = match self.model.manifest.weight_family {
            WeightFamily::Trellis | WeightFamily::BlockQuant => true,
            WeightFamily::Fv51 => false,
        };
        let op = if w.is_output {
            "k_q6k_head"
        } else if tiled
            && (w.experts == 1 && batch >= MOE_TILE_SIMT_THRESHOLD
                || w.experts > 1 && batch >= MOE_TILE_SIMT_THRESHOLD * ACTIVE_EXPERTS)
            && w.height.is_multiple_of(16)
            && w.width.is_multiple_of(16)
            && w.height <= 3072
            && w.width <= 3072
        {
            "k_q4k_gemm_prefill"
        } else if w.experts > 1 {
            "k_q4k_moe_dec"
        } else {
            "k_q4k_mm_dec"
        };
        self.op(op, args, &[x.clone(), w.binding.clone(), ids.clone()])
    }
    /// Standard GGML matrix, including uncompressed control projections.
    pub fn quant(
        &mut self,
        name: &str,
        x: &BufferBinding,
        ids: &BufferBinding,
        batch: u32,
    ) -> Result<BufferBinding> {
        let w = self.model.resolve_quant(name)?;
        self.quant_resolved(&w, x, ids, batch)
    }
    pub(crate) fn project_resolved(
        &mut self,
        w: &ProjWeight,
        x: &BufferBinding,
        ids: &BufferBinding,
        batch: u32,
    ) -> Result<BufferBinding> {
        match w {
            ProjWeight::Trellis(t) => self.trellis_resolved(t, x, ids, batch),
            ProjWeight::Quant(q) => self.quant_resolved(q, x, ids, batch),
            ProjWeight::Fv51(w) => self.fv51_resolved(w, x, ids, batch),
        }
    }
    /// Lay out one normalized row per token as the first expert stage reads it.
    pub(crate) fn expert_inputs(&mut self, x: &BufferBinding, batch: u32) -> Result<BufferBinding> {
        let height = match self.model.manifest.weight_family {
            WeightFamily::Trellis => 16,
            WeightFamily::BlockQuant => 8,
            // The eight slots of a token read one shared row.
            WeightFamily::Fv51 => return Ok(x.clone()),
        };
        let args = Args {
            height,
            batch,
            ..Args::default()
        };
        self.op("k_expand", args, std::slice::from_ref(x))
    }
    #[allow(dead_code)]
    pub(crate) fn project(
        &mut self,
        stem: &str,
        x: &BufferBinding,
        ids: &BufferBinding,
        batch: u32,
    ) -> Result<BufferBinding> {
        match self.model.manifest.weight_family {
            WeightFamily::Trellis => self.trellis(stem, x, ids, batch, None),
            WeightFamily::BlockQuant => self.quant(&format!("{stem}.weight"), x, ids, batch),
            WeightFamily::Fv51 => {
                let (layer, name) = stem
                    .strip_prefix("blk.")
                    .and_then(|s| s.split_once('.'))
                    .ok_or(Error::Missing)?;
                let layer = layer.parse().map_err(|_| Error::Missing)?;
                let w = self.model.resolve_fv51(layer, name)?;
                self.project_resolved(&w, x, ids, batch)
            }
        }
    }
}
