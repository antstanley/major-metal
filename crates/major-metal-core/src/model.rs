use crate::{Bytes, ModelId, TokenizerId, limits::*};
use std::collections::HashMap;

/// Model matrix storage selected from verified metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightFamily {
    Trellis,
    BlockQuant,
    /// Neutrino-2 scalar and trellis codes in an `FV51MAC1` container.
    Fv51,
}
/// GGML type tags supported for ordinary weights and controls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum QuantFormat {
    F32 = 0,
    F16 = 1,
    Q5_0 = 6,
    Q8_0 = 8,
    Q4K = 12,
    Q6K = 14,
    Bf16 = 30,
}
/// Codebook family recorded by the trellis descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum TrellisKind {
    Hash = 0,
    Nvfp4 = 2,
    Vhash = 3,
}
/// Logical weight. Offsets are absolute. Grouped heads refer to the first group.
#[derive(Debug, Clone)]
pub struct TrellisTensorDesc {
    pub weight_name: String,
    pub rot_in: u32,
    pub rot_out: u32,
    pub codes_offset_bytes: Bytes,
    pub codes_bytes: Bytes,
    pub desc_offset_bytes: Bytes,
    pub gamma_offset_bytes: Bytes,
    pub signs_offset_bytes: Bytes,
    pub scale_offset_bytes: Bytes,
    pub rbs_offset_bytes: Bytes,
    pub kind: TrellisKind,
    pub bit_rate_min: u8,
    pub bit_rate_max: u8,
}
/// Bounds-checked GGUF descriptor, with contiguous dimension first.
#[derive(Debug, Clone)]
pub struct QuantTensorDesc {
    pub name: String,
    pub ggml_type: QuantFormat,
    pub dims: Vec<u64>,
    pub data_offset_bytes: Bytes,
    pub byte_length: Bytes,
}
/// Geometry fixed by the only architecture accepted by the loader.
#[derive(Debug)]
pub struct ModelManifest {
    pub id: ModelId,
    pub file_path: String,
    pub file_size_bytes: Bytes,
    pub weight_family: WeightFamily,
    pub bits_per_weight: f64,
    pub trellis_tensors: HashMap<String, TrellisTensorDesc>,
    pub quant_tensors: HashMap<String, QuantTensorDesc>,
}
impl ModelManifest {
    pub const GGUF_VERSION: u32 = GGUF_VERSION_REQUIRED;
    pub const ARCHITECTURE: &str = "inkling2_loop";
    pub const BLOCK_COUNT: u32 = LAYERS;
    pub const LOOP_START: u32 = 6;
    pub const LOOP_END: u32 = 18;
    pub const LOOP_COUNT: u32 = 3;
    pub const EMBEDDING_DIM: u32 = EMBEDDING;
    pub const HEAD_COUNT: u32 = HEADS;
    pub const KV_HEAD_COUNT: u32 = KV_HEADS;
    pub const HEAD_DIM: u32 = crate::limits::HEAD_DIM;
    pub const EXPERT_COUNT: u32 = EXPERTS;
    pub const EXPERT_USED_COUNT: u32 = ACTIVE_EXPERTS;
    pub const EXPERT_FFN_DIM: u32 = EXPERT_DIM;
    pub const VOCAB_SIZE_PADDED: u32 = PADDED_VOCAB;
    pub const VOCAB_SIZE_UNPADDED: u32 = VOCAB;
}
/// Token IDs always refer to the unpadded vocabulary.
#[derive(Debug, Clone)]
pub struct TokenizerVocab {
    pub id: TokenizerId,
    pub vocab_size: u32,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub eot_token_id: u32,
    pub think_start_token_id: u32,
    pub think_end_token_id: u32,
    pub merge_count: u32,
}
impl TokenizerVocab {
    pub const PRE_TOKENIZER: &str = "gpt4o_bpe";
}
/// Borrowed vocabulary avoids retaining a second copy of GGUF strings.
pub struct TokenizerData<'a> {
    pub vocab: TokenizerVocab,
    pub tokens: Vec<&'a str>,
    pub merges: Vec<&'a str>,
}
/// Physical row format, shared by disk and GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvMode {
    Fp16,
    Kv8,
    WhtKv4,
}
impl KvMode {
    /// Row size includes quantization metadata.
    #[must_use]
    pub const fn row_bytes(self) -> u64 {
        let n = match self {
            Self::Fp16 => 256,
            Self::Kv8 => 128,
            Self::WhtKv4 => KV_WHT4_ROW_BYTES,
        };
        assert!(n >= KV_WHT4_ROW_BYTES);
        assert!(n <= 256);
        n
    }
}
