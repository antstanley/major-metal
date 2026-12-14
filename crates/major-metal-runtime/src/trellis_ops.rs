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
        let rot = |input: &BufferBinding| {
            [
                input.clone(),
                signs.clone(),
                scales.clone(),
                tile.clone(),
                ids.clone(),
            ]
        };
        let op = if moe {
            "k_trellis_rot_in_grp"
        } else {
            "k_trellis_rot_in"
        };
        let rotated = self.op(op, args, &rot(x))?;
        let kernel = projection(group, moe, batch, stem);
        let y = self.op(
            kernel,
            args,
            &[
                rotated,
                codes,
                tile.clone(),
                weight("gamma")?,
                weight("scale")?,
                self.model.tensor("output.trellis_lut")?,
                rbs,
                ids.clone(),
            ],
        )?;
        if out == 1 {
            return Ok(y);
        }
        args.block = out;
        let op = if moe {
            "k_trellis_rot_out_grp"
        } else {
            "k_trellis_rot_out"
        };
        self.op(op, args, &rot(&y))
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
fn projection(group: Option<u32>, moe: bool, batch: u32, stem: &str) -> &'static str {
    if group.is_some() {
        "k_trellis_mm_head_b1"
    } else if moe {
        if batch > ACTIVE_EXPERTS {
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
