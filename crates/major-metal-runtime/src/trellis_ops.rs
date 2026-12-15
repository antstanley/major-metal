use crate::{Commands, Error, Result, TrellisWeight, Weights};
use major_metal_core::{abi::Args, limits::*, ports::BufferBinding};

impl Weights {
    pub(crate) fn resolve_trellis(&self, stem: &str, group: Option<u32>) -> Result<TrellisWeight> {
        let suffix = group.map_or_else(String::new, |g| format!("_{g}"));
        let key = |s: &str| format!("{stem}.trellis_{s}{suffix}");
        let weight = |s: &str| self.tensor(&key(s));
        let codes = weight("codes")?;
        let desc = weight("desc")?;
        let signs = weight("signs")?;
        let io = self.directory.contains_key(&key("io_scale"));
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
        let (mut args, rot_out) = trellis_matrix_args(self, stem, group, 1, io, moe)?;
        args.length = codes.extent_bytes.0;
        Ok(TrellisWeight {
            codes,
            desc,
            signs,
            scales,
            gamma: weight("gamma")?,
            scale: weight("scale")?,
            lut: self.tensor("output.trellis_lut")?,
            rbs,
            args,
            rot_out,
            moe,
            is_attn_output: stem.ends_with("attn_output"),
            is_grouped: group.is_some(),
        })
    }
}

impl Commands<'_> {
    /// Decode a batch of token rows and apply the 9-way inverse DCT and signed FWHT.
    pub fn trellis_embed(&mut self, tokens: &[u32]) -> Result<BufferBinding> {
        if tokens.is_empty() || tokens.len() > 1024 || tokens.iter().any(|id| *id >= VOCAB) {
            return Err(Error::InvalidConfig);
        }
        let ids = self.upload_u32s(tokens)?;
        let resolved;
        let parts = if let Some(cached) = &self.model.resolved.token_embd_trellis {
            cached
        } else {
            let weight = |s: &str| self.model.tensor(&format!("token_embd.trellis_{s}"));
            resolved = [
                weight("codes")?,
                weight("rows")?,
                weight("desc")?,
                weight("scale")?,
                weight("signs")?,
                weight("lut")?,
            ];
            &resolved
        };
        let args = Args {
            batch: u32::try_from(tokens.len())?,
            length: parts[0].extent_bytes.0,
            ..Args::default()
        };
        self.op(
            "k_trellis_embed",
            args,
            &[
                ids,
                parts[0].clone(),
                parts[1].clone(),
                parts[2].clone(),
                parts[3].clone(),
                parts[4].clone(),
                parts[5].clone(),
            ],
        )
    }
    pub(crate) fn trellis_resolved(
        &mut self,
        w: &TrellisWeight,
        x: &BufferBinding,
        ids: &BufferBinding,
        batch: u32,
    ) -> Result<BufferBinding> {
        let mut args = Args { batch, ..w.args };
        let rot = |x: &BufferBinding| {
            [
                x.clone(),
                w.signs.clone(),
                w.scales.clone(),
                w.desc.clone(),
                ids.clone(),
            ]
        };
        let op = rotation(w.moe, true);
        let rotated = self.op(op, args, &rot(x))?;
        let kernel = projection(w.is_grouped, w.moe, batch, w.is_attn_output);
        let inputs = [
            rotated,
            w.codes.clone(),
            w.desc.clone(),
            w.gamma.clone(),
            w.scale.clone(),
            w.lut.clone(),
            w.rbs.clone(),
            ids.clone(),
        ];
        let y = if !w.moe && !w.is_grouped && batch >= 8 && batch.is_multiple_of(8) {
            self.dense_tile(args, &inputs)?
        } else {
            self.op(kernel, args, &inputs)?
        };
        if w.rot_out == 1 {
            return Ok(y);
        }
        args.block = w.rot_out;
        let op = rotation(w.moe, false);
        self.op(op, args, &rot(&y))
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
        let w = self.model.resolve_trellis(stem, group)?;
        self.trellis_resolved(&w, x, ids, batch)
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
}

fn trellis_matrix_args(
    model: &Weights,
    stem: &str,
    group: Option<u32>,
    batch: u32,
    io: bool,
    moe: bool,
) -> Result<(Args, u32)> {
    let name = format!("{stem}.weight");
    let desc = model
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

fn rotation(moe: bool, input: bool) -> &'static str {
    match (moe, input) {
        (true, true) => "k_trellis_rot_in_grp",
        (true, false) => "k_trellis_rot_out_grp",
        (false, true) => "k_trellis_rot_in",
        (false, false) => "k_trellis_rot_out",
    }
}

fn projection(is_grouped: bool, moe: bool, batch: u32, is_attn_output: bool) -> &'static str {
    if is_grouped {
        "k_trellis_mm_head_b1"
    } else if moe {
        if batch >= MOE_TILE_SIMT_THRESHOLD * ACTIVE_EXPERTS {
            "k_trellis_mm_moe_tiled"
        } else if batch > ACTIVE_EXPERTS {
            "k_trellis_mm_moe_simt"
        } else {
            "k_trellis_mm_moe_b1"
        }
    } else if is_attn_output {
        "k_trellis_mm_hash_b1"
    } else {
        "k_trellis_mm_dec_grp"
    }
}
