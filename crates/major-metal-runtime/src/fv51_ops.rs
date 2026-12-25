//! Neutrino-2 projections. An input is rotated once, then the packed rows are applied. There
//! is no output rotation. All sums use FP32, so scalar and batched rows agree exactly.
use crate::{Commands, Error, ProjWeight, QuantWeight, Result, Weights};
use major_metal_core::{abi::Args, limits::*, ports::BufferBinding};
use major_metal_format::{FV51_ATTENTION, FV51_ROTATIONS, fv51_attention_bits};

/// Layers whose query and output projections carry a low-rank correction.
const LOW_RANK_LAYERS: std::ops::Range<u32> = 6..18;
/// Output tables: names of the codes and scales, code width tag, rows and first output row.
const HEAD_TABLES: [(&str, &str, u32, u32, u32); 3] = {
    let [n4, n3, trellis, _] = FV51_HEAD_ROWS;
    [
        ("t1_pay", "t1_sc", 4, n4, 0),
        ("t2_pay", "t2_sc", 3, n3, n4),
        ("t3_pay", "t3_al", TRELLIS_TAG, trellis, n4 + n3),
    ]
};
const HEAD_PLAIN_START: u32 = VOCAB - FV51_HEAD_ROWS[3];
/// `k_fv51_mm_*` tag for rate-8 trellis codes, which hold two bits per weight.
const TRELLIS_TAG: u32 = 8;

/// Orthogonal input rotation `(Q x H_block)(signs * x)`.
pub(crate) struct Rotation {
    signs: BufferBinding,
    mix: BufferBinding,
    order: u32,
    block: u32,
}
enum Codes {
    /// `y = Wx' + A(Bx)`. The correction uses the input before rotation.
    Dense {
        tag: u32,
        low_rank: Option<[QuantWeight; 2]>,
    },
    /// Routed experts. Stage 0 maps one shared input to the gate and up values.
    Experts { stage: u32, meta: BufferBinding },
}
pub(crate) struct Fv51Weight {
    rotation: Rotation,
    codes: BufferBinding,
    scales: BufferBinding,
    lut: BufferBinding,
    width: u32,
    height: u32,
    kind: Codes,
}
struct Table {
    codes: BufferBinding,
    scales: BufferBinding,
    tag: u32,
    height: u32,
    start: u32,
}
/// Embedding and output tables, which no layer owns.
pub(crate) struct Fv51Globals {
    embed: [BufferBinding; 12],
    rotation: Rotation,
    tables: [Table; 3],
    lut: BufferBinding,
    plain: QuantWeight,
    rows: BufferBinding,
}

impl Weights {
    fn rotation(&self, prefix: &str, name: &str, order: u32, block: u32) -> Result<Rotation> {
        assert!(matches!(order, 3 | 9));
        assert!(block.is_power_of_two());
        Ok(Rotation {
            signs: self.tensor(&format!("{prefix}sg{name}"))?,
            mix: self.tensor(&format!("{prefix}Q{name}"))?,
            order,
            block,
        })
    }
    fn layer_rotation(&self, layer: u32, name: &str) -> Result<Rotation> {
        let found = FV51_ROTATIONS.iter().find(|(n, ..)| *n == name);
        let (_, order, block) = *found.ok_or(Error::Missing)?;
        self.rotation(
            &format!("L{layer:02}."),
            &format!(".{name}"),
            u32::try_from(order)?,
            u32::try_from(block)?,
        )
    }
    /// Resolve one projection by its canonical GGUF stem.
    pub(crate) fn resolve_fv51(&self, layer: u32, stem: &str) -> Result<ProjWeight> {
        let weight = match stem {
            "attn_q" => self.dense(layer, "q")?,
            "attn_k" => self.dense(layer, "k")?,
            "attn_v" => self.dense(layer, "v")?,
            "attn_gate" => self.dense(layer, "og")?,
            "attn_rel" => self.dense(layer, "rel")?,
            "attn_output" => self.dense(layer, "o")?,
            "ffn_gate_up_exps" => self.routed(layer, "gu")?,
            "ffn_down_exps" => self.routed(layer, "dn")?,
            _ => {
                let name = format!("blk.{layer}.{stem}.weight");
                return self.resolve_quant(&name).map(ProjWeight::Quant);
            }
        };
        assert!(layer < LAYERS);
        assert!(weight.width > 0);
        Ok(ProjWeight::Fv51(Box::new(weight)))
    }
    fn dense(&self, layer: u32, name: &str) -> Result<Fv51Weight> {
        let found = FV51_ATTENTION.iter().find(|(n, ..)| *n == name);
        let (_, width, height, rotation) = *found.ok_or(Error::Missing)?;
        let key = |s: &str| format!("L{layer:02}.attn.{name}.{s}");
        let low_rank = if LOW_RANK_LAYERS.contains(&layer) && matches!(name, "q" | "o") {
            Some([
                self.resolve_quant(&key("eora_B"))?,
                self.resolve_quant(&key("eora_A"))?,
            ])
        } else {
            None
        };
        assert!(width > 0);
        assert!(height > 0);
        Ok(Fv51Weight {
            rotation: self.layer_rotation(layer, rotation)?,
            codes: self.tensor(&key("pay"))?,
            scales: self.tensor(&key("sc"))?,
            lut: self.tensor("exp_lut_i8")?,
            width: u32::try_from(width)?,
            height: u32::try_from(height)?,
            kind: Codes::Dense {
                tag: fv51_attention_bits(layer, name),
                low_rank,
            },
        })
    }
    fn routed(&self, layer: u32, name: &str) -> Result<Fv51Weight> {
        let (stage, width) = match name {
            "gu" => (0, EMBEDDING),
            "dn" => (1, EXPERT_DIM),
            _ => return Err(Error::Missing),
        };
        let key = |s: &str| format!("L{layer:02}.moe.{s}");
        Ok(Fv51Weight {
            rotation: self.layer_rotation(layer, name)?,
            codes: self.tensor(&key(&format!("{name}_pay")))?,
            scales: self.tensor(&key(&format!("{name}_al")))?,
            lut: self.tensor("exp_lut_i8")?,
            width,
            height: EMBEDDING,
            kind: Codes::Experts {
                stage,
                meta: self.tensor(&key("meta"))?,
            },
        })
    }
    pub(crate) fn resolve_fv51_globals(&self) -> Result<Fv51Globals> {
        let table = |(codes, scales, tag, height, start): (&str, &str, u32, u32, u32)| {
            Ok::<_, Error>(Table {
                codes: self.tensor(&format!("head.{codes}"))?,
                scales: self.tensor(&format!("head.{scales}"))?,
                tag,
                height,
                start,
            })
        };
        let [t1, t2, t3] = HEAD_TABLES;
        let embed = |name: &str| self.tensor(&format!("embed.{name}"));
        Ok(Fv51Globals {
            embed: [
                embed("tier_of_tok")?,
                embed("row_of_tok")?,
                embed("q4_q")?,
                embed("q4_sc")?,
                embed("q3_q")?,
                embed("q3_sc")?,
                embed("tail_p")?,
                embed("tail_al")?,
                embed("t0_w")?,
                self.tensor("vocab_lut_i8")?,
                embed("sg")?,
                embed("Q")?,
            ],
            rotation: self.rotation("head.", "", 9, 256)?,
            tables: [table(t1)?, table(t2)?, table(t3)?],
            lut: self.tensor("vocab_lut_i8")?,
            plain: self.resolve_quant("head.t0_w")?,
            rows: self.tensor("head.inv_perm")?,
        })
    }
}

fn dense_kernel(batch: u32) -> &'static str {
    // One row has its own pipeline, because the tiled loop lowers its SIMD occupancy.
    if batch == 1 {
        "k_fv51_mm_b1"
    } else {
        "k_fv51_mm_tiled"
    }
}

impl Commands<'_> {
    fn rotate(&mut self, r: &Rotation, x: &BufferBinding, batch: u32) -> Result<BufferBinding> {
        let args = Args {
            width: r.order * r.block,
            height: r.order,
            block: r.block,
            batch,
            ..Args::default()
        };
        self.op(
            "k_fv51_rot",
            args,
            &[x.clone(), r.signs.clone(), r.mix.clone()],
        )
    }
    /// Apply one matrix. `batch` counts output rows: token rows, or eight slots per token.
    pub(crate) fn fv51_resolved(
        &mut self,
        w: &Fv51Weight,
        x: &BufferBinding,
        ids: &BufferBinding,
        batch: u32,
    ) -> Result<BufferBinding> {
        let args = Args {
            width: w.width,
            height: w.height,
            batch,
            ..Args::default()
        };
        assert!(batch > 0);
        assert_eq!(w.width, w.rotation.order * w.rotation.block);
        match &w.kind {
            Codes::Dense { tag, low_rank } => {
                let rotated = self.rotate(&w.rotation, x, batch)?;
                let inputs = [rotated, w.codes.clone(), w.scales.clone(), w.lut.clone()];
                let args = Args { tag: *tag, ..args };
                let y = self.op(dense_kernel(batch), args, &inputs)?;
                let Some([down, up]) = low_rank else {
                    return Ok(y);
                };
                let inner = self.quant_resolved(down, x, x, batch)?;
                let correction = self.quant_resolved(up, &inner, &inner, batch)?;
                let add = Args {
                    width: w.height,
                    batch,
                    ..Args::default()
                };
                self.op("k_sum", add, &[y, correction])
            }
            Codes::Experts { stage, meta } => {
                let shared = *stage == 0;
                let rows = if shared {
                    batch / ACTIVE_EXPERTS
                } else {
                    batch
                };
                let rotated = self.rotate(&w.rotation, x, rows)?;
                let mut args = Args {
                    experts: EXPERTS,
                    flags: u32::from(shared),
                    length: w.codes.extent_bytes.0,
                    ..args
                };
                args.param[0] = *stage;
                let inputs = [
                    rotated,
                    w.codes.clone(),
                    w.scales.clone(),
                    meta.clone(),
                    w.lut.clone(),
                    ids.clone(),
                ];
                self.op("k_fv51_moe", args, &inputs)
            }
        }
    }
    /// Decode one embedding row per token from the table that holds it.
    pub(crate) fn fv51_embed(&mut self, tokens: &[u32]) -> Result<BufferBinding> {
        if tokens.is_empty() || tokens.iter().any(|id| *id >= VOCAB) {
            return Err(Error::InvalidConfig);
        }
        let globals = self.model.resolved.fv51.as_ref().ok_or(Error::Missing)?;
        let mut inputs = Vec::with_capacity(globals.embed.len() + 1);
        inputs.push(self.upload_u32s(tokens)?);
        inputs.extend(globals.embed.iter().cloned());
        let args = Args {
            batch: u32::try_from(tokens.len())?,
            ..Args::default()
        };
        let out = self.op("k_fv51_embed", args, &inputs)?;
        assert_eq!(inputs.len(), 13);
        assert_eq!(
            out.extent_bytes.0,
            tokens.len() as u64 * u64::from(EMBEDDING) * 4
        );
        Ok(out)
    }
    /// Fill one buffer in table order, then gather it into token order with the softcap.
    pub(crate) fn fv51_head(&mut self, x: &BufferBinding) -> Result<BufferBinding> {
        let globals = self.model.resolved.fv51.as_ref().ok_or(Error::Missing)?;
        let rotated = self.rotate(&globals.rotation, x, 1)?;
        let output = self.scratch(u64::from(VOCAB) * 4)?;
        let part = |start: u32, rows: u32| {
            crate::kv_cache::region(&output, u64::from(start) * 4, u64::from(rows) * 4)
        };
        for t in &globals.tables {
            let args = Args {
                width: EMBEDDING,
                height: t.height,
                batch: 1,
                tag: t.tag,
                ..Args::default()
            };
            let inputs = [
                rotated.clone(),
                t.codes.clone(),
                t.scales.clone(),
                globals.lut.clone(),
            ];
            self.encode_into(dense_kernel(1), args, &inputs, part(t.start, t.height)?)?;
        }
        let w = &globals.plain;
        let plain = Args {
            width: w.width,
            height: w.height,
            batch: 1,
            parts: 1,
            tag: w.tag,
            experts: w.experts,
            length: w.length,
            ..Args::default()
        };
        // The plain rows use the input before rotation.
        self.encode_into(
            "k_q4k_mm_dec",
            plain,
            &[x.clone(), w.binding.clone(), x.clone()],
            part(HEAD_PLAIN_START, w.height)?,
        )?;
        assert_eq!(HEAD_PLAIN_START + w.height, VOCAB);
        assert_eq!(output.extent_bytes.0, u64::from(VOCAB) * 4);
        let args = Args {
            batch: 1,
            ..Args::default()
        };
        self.op("k_fv51_gather", args, &[output, globals.rows.clone()])
    }
}
