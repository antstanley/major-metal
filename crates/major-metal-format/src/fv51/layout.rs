//! The exact tensor set of a Neutrino-2 file and its mapping to engine names.
use super::{BYTE, F16, F32, FV51_ATTENTION, FV51_ROTATIONS, SIGNED, U32, fv51_attention_bits};
use major_metal_core::limits::*;

/// How a source tensor enters the model directory.
pub(super) enum Target {
    Keep,
    /// A flat payload whose length depends on the rates in the file.
    Payload,
    Rename(String),
    /// Each outer row becomes one named tensor.
    Split(Vec<String>),
    /// Stored in another order. The loader copies it into the converted buffer.
    Convert(String),
    /// Redundant expansion of a lookup table.
    Skip,
}
pub(super) struct Expected {
    pub source: String,
    pub tag: u32,
    pub dims: Vec<u64>,
    pub target: Target,
}

fn item(source: String, tag: u32, shape: &[u64], target: Target) -> Expected {
    assert!(!source.is_empty());
    assert!((1..=4).contains(&shape.len()));
    Expected {
        source,
        tag,
        dims: shape.iter().rev().copied().collect(),
        target,
    }
}

/// The complete tensor set, with row-major shapes as published.
pub(super) fn expected() -> Vec<Expected> {
    let mut all = globals();
    for i in 0..LAYERS {
        packed_layer(&mut all, i);
        control_layer(&mut all, i);
        if (6..18).contains(&i) {
            looped_layer(&mut all, i);
        }
    }
    assert!(all.len() > LAYERS as usize);
    assert!(all.len() <= FV51_ENTRIES_MAX as usize);
    all
}

fn globals() -> Vec<Expected> {
    let vocab = u64::from(VOCAB);
    let [e4, e3, tail, plain] = FV51_EMBED_ROWS.map(u64::from);
    let [h4, h3, ht, h0] = FV51_HEAD_ROWS.map(u64::from);
    let keep: [(&str, u32, &[u64]); 23] = [
        ("embed.sg", F32, &[2304]),
        ("embed.Q", F32, &[9, 9]),
        ("embed.tier_of_tok", BYTE, &[vocab]),
        ("embed.row_of_tok", U32, &[vocab]),
        ("embed.q4_q", BYTE, &[e4, 1152]),
        ("embed.q4_sc", F16, &[e4, 18]),
        ("embed.q3_q", BYTE, &[e3, 864]),
        ("embed.q3_sc", F16, &[e3, 18]),
        ("embed.tail_p", BYTE, &[tail, 4, 126]),
        ("embed.tail_al", F16, &[tail]),
        ("embed.t0_w", F32, &[plain, 2304]),
        ("head.sg", F32, &[2304]),
        ("head.Q", F32, &[9, 9]),
        ("head.t1_pay", BYTE, &[h4 * 1152]),
        ("head.t1_sc", F16, &[h4 * 18]),
        ("head.t2_pay", BYTE, &[h3 * 864]),
        ("head.t2_sc", F16, &[h3 * 18]),
        ("head.t3_pay", BYTE, &[ht * 576]),
        ("head.t3_al", F16, &[ht]),
        ("head.t0_w", F16, &[h0, 2304]),
        ("head.inv_perm", U32, &[vocab]),
        ("exp_lut_i8", SIGNED, &[1024, 4]),
        ("vocab_lut_i8", SIGNED, &[1024, 4]),
    ];
    let mut all: Vec<_> = keep
        .into_iter()
        .map(|(name, tag, shape)| item(name.into(), tag, shape, Target::Keep))
        .collect();
    for name in ["exp_cb128k", "vocab_cb128k"] {
        all.push(item(name.into(), F16, &[16_384, 4], Target::Skip));
    }
    for (source, name) in [
        ("side.embed_tokens.embed_norm.weight", "token_embd_norm"),
        ("side.norm.weight", "output_norm"),
        ("side.final_input.query", "output_res_query"),
    ] {
        let target = Target::Rename(format!("{name}.weight"));
        all.push(item(source.into(), F32, &[2304], target));
    }
    let bias = (0..LAYERS).map(|i| format!("blk.{i}.exp_probs_b.bias"));
    let bias = Target::Split(bias.collect());
    all.push(item("router_bias".into(), F32, &[24, 128], bias));
    let query = (6..18).map(|i| format!("blk.{i}.loop_msg_query.weight"));
    let query = Target::Split(query.collect());
    let source = "side.message_input.query".into();
    all.push(item(source, F32, &[12, 4, 2304], query));
    assert!(all.len() > keep.len());
    assert!(all.iter().all(|e| !e.dims.is_empty()));
    all
}

fn packed_layer(all: &mut Vec<Expected>, i: u32) {
    let before = all.len();
    let p = format!("L{i:02}");
    let mut keep = |name: String, tag: u32, shape: &[u64]| {
        all.push(item(format!("{p}.{name}"), tag, shape, Target::Keep));
    };
    for (name, order, block) in FV51_ROTATIONS {
        keep(format!("sg.{name}"), F32, &[order * block]);
        keep(format!("Q.{name}"), F32, &[order, order]);
    }
    for (name, w, h, _) in FV51_ATTENTION {
        let bits = u64::from(fv51_attention_bits(i, name));
        let group = if bits == 5 { 64 } else { 128 };
        keep(format!("attn.{name}.pay"), BYTE, &[w * h * bits / 8]);
        keep(format!("attn.{name}.sc"), F16, &[w * h / group]);
        if (6..18).contains(&i) && matches!(name, "q" | "o") {
            keep(format!("attn.{name}.eora_A"), F16, &[h, 32]);
            keep(format!("attn.{name}.eora_B"), F16, &[32, w]);
        }
    }
    for stage in ["gu", "dn"] {
        keep(format!("moe.{stage}_al"), F16, &[128, 2304]);
    }
    keep("moe.meta".into(), U32, &[128, 4]);
    for stage in ["gu", "dn"] {
        let source = format!("{p}.moe.{stage}_pay");
        all.push(item(source, BYTE, &[1], Target::Payload));
    }
    assert!(all.len() > before);
    assert!(i < LAYERS);
}

/// Source name, type, row-major shape, engine name and whether the stored order differs.
type Control = (&'static str, u32, &'static [u64], &'static str, bool);
const LOCAL_CONTROLS: [Control; 4] = [
    ("input_layernorm.weight", F32, &[2304], "attn_norm", false),
    (
        "attention_input.query",
        F32,
        &[2304],
        "attn_res_query",
        false,
    ),
    (
        "self_attn.k_proj.sconv.conv1d.weight",
        F32,
        &[1024, 1, 4],
        "attn_k_conv",
        false,
    ),
    (
        "self_attn.v_proj.sconv.conv1d.weight",
        F32,
        &[1024, 1, 4],
        "attn_v_conv",
        false,
    ),
];
const GLOBAL_CONTROLS: [Control; 8] = [
    (
        "q_input_layernorm.weight",
        F32,
        &[2304],
        "attn_q_inp_norm",
        false,
    ),
    (
        "k_input_layernorm.weight",
        F32,
        &[2304],
        "attn_k_inp_norm",
        false,
    ),
    (
        "v_input_layernorm.weight",
        F32,
        &[2304],
        "attn_v_inp_norm",
        false,
    ),
    (
        "attention_input.query",
        F32,
        &[3, 2304],
        "attn_res_query",
        false,
    ),
    (
        "self_attn.k_proj.sconv.static_weight",
        F32,
        &[4, 1024],
        "attn_k_conv",
        true,
    ),
    (
        "self_attn.k_proj.sconv.weight_proj.weight",
        F32,
        &[32, 2304],
        "attn_k_conv_proj",
        false,
    ),
    (
        "self_attn.v_proj.sconv.static_weight",
        F32,
        &[4, 1024],
        "attn_v_conv",
        true,
    ),
    (
        "self_attn.v_proj.sconv.weight_proj.weight",
        F32,
        &[32, 2304],
        "attn_v_conv_proj",
        false,
    ),
];
const LAYER_CONTROLS: [Control; 9] = [
    ("mlp_input.query", F32, &[2304], "ffn_res_query", false),
    (
        "post_attention_layernorm.weight",
        F32,
        &[2304],
        "ffn_norm",
        false,
    ),
    (
        "post_attention_convolution.conv1d.weight",
        F32,
        &[2304, 1, 4],
        "attn_post_conv",
        false,
    ),
    (
        "post_mlp_convolution.conv1d.weight",
        F32,
        &[2304, 1, 4],
        "ffn_post_conv",
        false,
    ),
    (
        "self_attn.q_proj.norm.scale",
        F32,
        &[24, 128],
        "attn_q_clip",
        false,
    ),
    (
        "self_attn.relative_position_bias.norm.scale",
        F32,
        &[24, 16],
        "attn_rel_clip",
        false,
    ),
    (
        "self_attn.relative_position_bias.proj",
        F32,
        &[16, 1024],
        "attn_rel_bias",
        true,
    ),
    (
        "self_attn.sink_proj.weight",
        F32,
        &[24, 2304],
        "attn_sink_proj",
        false,
    ),
    ("mlp.gate.weight", F16, &[128, 2304], "ffn_gate_inp", false),
];

fn control_layer(all: &mut Vec<Expected>, i: u32) {
    let before = all.len();
    let kind = if i % 6 == 5 {
        &GLOBAL_CONTROLS[..]
    } else {
        &LOCAL_CONTROLS[..]
    };
    for (source, tag, shape, name, convert) in kind.iter().chain(&LAYER_CONTROLS) {
        // The first layer has no history to query.
        if i == 0 && *source == "attention_input.query" {
            continue;
        }
        let name = format!("blk.{i}.{name}.weight");
        let target = if *convert {
            Target::Convert(name)
        } else {
            Target::Rename(name)
        };
        let source = format!("side.layers.{i}.{source}");
        all.push(item(source, *tag, shape, target));
    }
    assert!(all.len() > before);
    assert!(i < LAYERS);
}

fn looped_layer(all: &mut Vec<Expected>, i: u32) {
    let before = all.len();
    for (source, axis) in [("q", "q"), ("k", "k"), ("v", "v"), ("mlp", "ffn")] {
        for (part, name, shape) in [
            ("down_proj", "down", [64, 4608]),
            ("forget_gate_proj", "forget", [2304, 64]),
            ("message_gate_proj", "gain", [2304, 64]),
        ] {
            let source = format!("side.layers.{i}.{source}_message_gate.{part}.weight");
            let target = Target::Rename(format!("blk.{i}.loop_{axis}_ctrl_{name}.weight"));
            all.push(item(source, F16, &shape, target));
        }
    }
    assert_eq!(all.len(), before + 12);
    assert!((6..18).contains(&i));
}
