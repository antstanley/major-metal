use crate::{Commands, Error, Result};
use major_metal_core::{WeightFamily, abi::Args, limits::*, ports::BufferBinding};

impl Commands<'_> {
    pub(crate) fn embed(&mut self, ids: &BufferBinding) -> Result<BufferBinding> {
        self.embed_many(ids, 1)
    }
    pub(crate) fn embed_many(&mut self, ids: &BufferBinding, batch: u32) -> Result<BufferBinding> {
        let t = self
            .model
            .directory
            .get("token_embd.weight")
            .ok_or(Error::Missing)?;
        let args = Args {
            width: EMBEDDING,
            height: PADDED_VOCAB,
            tag: t.tag,
            batch,
            experts: 1,
            length: major_metal_format::row_bytes(t.tag, u64::from(EMBEDDING))?,
            ..Args::default()
        };
        self.op(
            "k_q4k_embed",
            args,
            &[ids.clone(), self.model.tensor("token_embd.weight")?],
        )
    }
    /// Standard GGML matrix, including uncompressed control projections.
    pub fn quant(
        &mut self,
        name: &str,
        x: &BufferBinding,
        ids: &BufferBinding,
        batch: u32,
    ) -> Result<BufferBinding> {
        let t = self.model.directory.get(name).ok_or(Error::Missing)?;
        let (w, h, experts) = match t.dims[..] {
            [w, h] => (w, h, 1),
            [w, h, e] => (w, h, e),
            _ => return Err(Error::InvalidConfig),
        };
        let args = Args {
            width: u32::try_from(w)?,
            height: u32::try_from(h)?,
            batch,
            parts: 1,
            tag: t.tag,
            experts: u32::try_from(experts)?,
            length: major_metal_format::row_bytes(t.tag, w)?,
            ..Args::default()
        };
        let op = if name == "output.weight" {
            "k_q6k_head"
        } else if (experts == 1 && batch >= MOE_TILE_SIMT_THRESHOLD
            || experts > 1 && batch >= MOE_TILE_SIMT_THRESHOLD * ACTIVE_EXPERTS)
            && h.is_multiple_of(16)
            && w.is_multiple_of(16)
            && h <= 3072
        {
            "k_q4k_gemm_prefill"
        } else if experts > 1 {
            "k_q4k_moe_dec"
        } else {
            "k_q4k_mm_dec"
        };
        self.op(
            op,
            args,
            &[x.clone(), self.model.tensor(name)?, ids.clone()],
        )
    }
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
        }
    }
}
