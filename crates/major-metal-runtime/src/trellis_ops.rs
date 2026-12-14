use crate::{Commands, Error, Result};
use major_metal_core::{abi::Args, limits::*, ports::BufferBinding};

impl Commands<'_> {
    /// Decode a batch of token rows and apply the 9-way inverse DCT and signed FWHT.
    pub fn trellis_embed(&mut self, tokens: &[u32]) -> Result<BufferBinding> {
        if tokens.is_empty() || tokens.len() > 1024 || tokens.iter().any(|id| *id >= VOCAB) {
            return Err(Error::InvalidConfig);
        }
        let ids = self.upload(
            &tokens
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
        )?;
        let weight = |s: &str| self.model.tensor(&format!("token_embd.trellis_{s}"));
        let codes = weight("codes")?;
        let args = Args {
            batch: u32::try_from(tokens.len())?,
            length: codes.extent_bytes.0,
            ..Args::default()
        };
        self.op(
            "k_trellis_embed",
            args,
            &[
                ids,
                codes,
                weight("rows")?,
                weight("desc")?,
                weight("scale")?,
                weight("signs")?,
                weight("lut")?,
            ],
        )
    }
    /// Project one or more inputs through a logical weight. MoE rows are ordered by
    /// selected expert, then part. Each part has independent signs and rotations.
    pub fn trellis(
        &mut self,
        stem: &str,
        x: &BufferBinding,
        ids: &BufferBinding,
        batch: u32,
        group: Option<u32>,
    ) -> Result<BufferBinding> {
        let suffix = group.map_or_else(String::new, |g| format!("_{g}"));
        let key = |s: &str| format!("{stem}.trellis_{s}{suffix}");
        let weight = |s: &str| self.model.tensor(&key(s));
        let codes = weight("codes")?;
        let tile = weight("desc")?;
        let signs = weight("signs")?;
        let io = self.model.directory.contains_key(&key("io_scale"));
        let scales = if io {
            weight("io_scale")?
        } else {
            signs.clone()
        };
        let rbs = if group.is_some() {
            weight("rbs")?
        } else {
            signs.clone()
        };
        let moe = stem.ends_with("exps");
        let (mut args, out) = self.matrix_args(stem, group, batch, io, moe)?;
        args.length = codes.extent_bytes.0;
        let rot = |x: &BufferBinding| {
            [
                x.clone(),
                signs.clone(),
                scales.clone(),
                tile.clone(),
                ids.clone(),
            ]
        };
        let op = rotation(moe, true);
        let rotated = self.op(op, args, &rot(x))?;
        let kernel = projection(group, moe, batch, stem);
        let inputs = [
            rotated,
            codes,
            tile.clone(),
            weight("gamma")?,
            weight("scale")?,
            self.model.tensor("output.trellis_lut")?,
            rbs,
            ids.clone(),
        ];
        let y = if !moe
            && group.is_none()
            && batch >= MOE_TILE_SIMT_THRESHOLD
            && batch.is_multiple_of(8)
        {
            self.dense_tile(args, &inputs)?
        } else {
            self.op(kernel, args, &inputs)?
        };
        if out == 1 {
            return Ok(y);
        }
        args.block = out;
        let op = rotation(moe, false);
        self.op(op, args, &rot(&y))
    }
    fn dense_tile(&mut self, a: Args, inputs: &[BufferBinding; 8]) -> Result<BufferBinding> {
        let out = self.scratch(4 * u64::from(a.batch) * u64::from(a.height))?;
        let start = self.cursor;
        let weights = self.op("k_trellis_wdec_fp16", a, &inputs[1..7])?;
        self.encode_into(
            "k_trellis_gemm_f16",
            a,
            &[inputs[0].clone(), weights],
            out.clone(),
        )?;
        // Metal tracks the next write after this weight tile's final read.
        assert!(self.cursor > start);
        assert!(out.offset_bytes.0 < start);
        self.cursor = start;
        Ok(out)
    }
    fn matrix_args(
        &self,
        stem: &str,
        group: Option<u32>,
        batch: u32,
        io: bool,
        moe: bool,
    ) -> Result<(Args, u32)> {
        let name = format!("{stem}.weight");
        let desc = self
            .model
            .manifest
            .trellis_tensors
            .get(&name)
            .ok_or(Error::Missing)?;
        let (width, height) = match stem.rsplit('.').next().ok_or(Error::Missing)? {
            "attn_gate" | "attn_q" => (2304, 3072),
            "attn_k" | "attn_v" => (2304, 1024),
            "attn_output" => (3072, 2304),
            "attn_rel" => (2304, 384),
            "attn_k_conv_proj" | "attn_v_conv_proj" => (2304, 32),
            "ffn_gate_up_exps" => (2304, 1152),
            "ffn_down_exps" => (1152, 2304),
            "output" => (
                2304,
                match group {
                    Some(0) => 138224,
                    Some(1) => 32544,
                    Some(2) => 29232,
                    _ => return Err(Error::InvalidConfig),
                },
            ),
            _ => return Err(Error::Missing),
        };
        let parts = if stem.ends_with("gate_up_exps") { 2 } else { 1 };
        let args = Args {
            width,
            height,
            batch,
            parts,
            experts: if moe { 128 } else { 1 },
            flags: u32::from(io) + 2 * u32::from(group.is_some()),
            block: desc.rot_in,
            length: 0,
            ..Args::default()
        };
        Ok((args, desc.rot_out))
    }
}
fn rotation(moe: bool, input: bool) -> &'static str {
    match (moe, input) {
        (true, true) => "k_trellis_rot_in_grp",
        (true, false) => "k_trellis_rot_out_grp",
        (false, true) => "k_trellis_rot_in",
        (false, false) => "k_trellis_rot_out",
    }
}
fn projection(group: Option<u32>, moe: bool, batch: u32, stem: &str) -> &'static str {
    if group.is_some() {
        "k_trellis_mm_head_b1"
    } else if moe {
        if batch >= MOE_TILE_SIMT_THRESHOLD * ACTIVE_EXPERTS {
            "k_trellis_mm_moe_tiled"
        } else if batch > ACTIVE_EXPERTS {
            "k_trellis_mm_moe_simt"
        } else {
            "k_trellis_mm_moe_b1"
        }
    } else if stem.ends_with("attn_output") {
        "k_trellis_mm_hash_b1"
    } else {
        "k_trellis_mm_dec_grp"
    }
}
