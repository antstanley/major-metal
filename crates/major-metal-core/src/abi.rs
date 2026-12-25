//! Checked dispatch signatures. The last binding holds this immutable uniform record.
//! Returning exact extents here lets scheduler and adapter validate independently.
use crate::{limits::*, ports::BackendError};
type Result<T> = std::result::Result<T, BackendError>;
const MATRIX_DIM_MAX: u32 = PADDED_VOCAB;
pub const CHUNK_MAX: u32 = 1024;
pub const ARG_BYTES: u64 = 64;
/// Word offsets are fixed by the Metal ABI. Byte lengths remain 64-bit.
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct Args {
    pub width: u32,
    pub height: u32,
    pub batch: u32,
    pub tag: u32,
    pub parts: u32,
    pub experts: u32,
    pub flags: u32,
    pub block: u32,
    pub param: [u32; 4],
    pub length: u64,
    pub offset: u64,
}
const _: () = {
    assert!(size_of::<Args>() == 64);
    assert!(std::mem::offset_of!(Args, param) == 32);
    assert!(std::mem::offset_of!(Args, length) == 48);
    assert!(std::mem::offset_of!(Args, offset) == 56);
};
/// Grid sizes are in threads. The final extent covers the uniform itself.
#[derive(Debug)]
pub struct Signature {
    pub grid: [u32; 3],
    pub threads: [u32; 3],
    pub bytes: Vec<u64>,
}
impl Signature {
    /// Each SIMD group owns one output or reduction.
    pub fn groups(groups: u32, y: u32, threads: u32, mut bytes: Vec<u64>) -> Result<Self> {
        let x = groups.checked_mul(threads).ok_or(BackendError::Grid)?;
        if x == 0 || y == 0 || bytes.contains(&0) {
            return Err(BackendError::Grid);
        }
        bytes.push(ARG_BYTES);
        assert!(x.is_multiple_of(threads));
        assert!(bytes.len() <= METAL_BUFFER_BINDINGS_MAX as usize);
        Ok(Self {
            grid: [x, y, 1],
            threads: [threads, 1, 1],
            bytes,
        })
    }
}
impl Args {
    /// Serialize without borrowing uninitialized padding or casting pointers.
    #[must_use]
    pub fn bytes(self) -> [u8; 64] {
        let mut data = [0; 64];
        let words = [
            self.width,
            self.height,
            self.batch,
            self.tag,
            self.parts,
            self.experts,
            self.flags,
            self.block,
            self.param[0],
            self.param[1],
            self.param[2],
            self.param[3],
        ];
        for (slot, word) in data.as_chunks_mut::<4>().0.iter_mut().zip(words) {
            *slot = word.to_le_bytes();
        }
        data[48..56].copy_from_slice(&self.length.to_le_bytes());
        data[56..64].copy_from_slice(&self.offset.to_le_bytes());
        assert_eq!(data[48], self.length.to_le_bytes()[0]);
        assert_eq!(data[0], self.width.to_le_bytes()[0]);
        data
    }
    /// Decode a complete host record before any command is encoded.
    #[must_use]
    pub fn read(bytes: &[u8; 64]) -> Self {
        let word = |i: usize| u32::from_le_bytes(bytes.as_chunks::<4>().0[i]);
        let big = |i: usize| u64::from_le_bytes(bytes.as_chunks::<8>().0[i]);
        let result = Self {
            width: word(0),
            height: word(1),
            batch: word(2),
            tag: word(3),
            parts: word(4),
            experts: word(5),
            flags: word(6),
            block: word(7),
            param: [word(8), word(9), word(10), word(11)],
            length: big(6),
            offset: big(7),
        };
        assert_eq!(result.bytes(), *bytes);
        assert_eq!(result.offset, big(7));
        result
    }
    /// Reject unsupported specializations and compute each exact shader footprint.
    pub fn signature(&self, name: &str) -> Result<Signature> {
        if !(1..=CHUNK_MAX).contains(&self.batch) {
            return Err(BackendError::Grid);
        }
        let n = u64::from(self.batch);
        let e = u64::from(EMBEDDING);
        match name {
            "k_trellis_embed" => {
                if self.length < 2 || self.length > 128 * MIB {
                    return Err(BackendError::Bounds);
                }
                Signature::groups(
                    9,
                    self.batch,
                    256,
                    vec![
                        4 * n * e,
                        4 * n,
                        self.length,
                        8 * 201024,
                        4 * 32,
                        2 * 201024,
                        288,
                        1016,
                    ],
                )
            }
            "k_trellis_rot_in" | "k_trellis_rot_in_grp" => self.rotation(false),
            "k_trellis_rot_out" | "k_trellis_rot_out_grp" => self.rotation(true),
            "k_trellis_mm_dec_grp"
            | "k_trellis_mm_hash_b1"
            | "k_trellis_mm_moe_b1"
            | "k_trellis_mm_head_b1"
            | "k_trellis_mm_moe_simt" => self.matrix(),
            "k_sparse_score_pages"
            | "k_sparse_split"
            | "k_sparse_top"
            | "k_emeans_ivf"
            | "k_sparse_background" => self.sparse(name),
            "k_slab_plan" | "k_slab_gather_wht4" | "k_attn_sparse_paged" => self.slab(name),
            "k_q4k_gemm_prefill"
            | "k_trellis_wdec_fp16"
            | "k_trellis_gemm_f16"
            | "k_trellis_mm_moe_tiled" => self.tiled(name),
            "k_fv51_rot" | "k_fv51_mm_b1" | "k_fv51_mm_tiled" | "k_fv51_moe" | "k_fv51_embed"
            | "k_fv51_gather" => self.fv51(name),
            "k_q4k_embed" => self.quant(true),
            "k_q4k_mm_dec" | "k_q4k_moe_dec" | "k_q6k_head" => self.quant(false),
            "k_attn_sparse" | "k_kv_wht4_pack" | "k_attn_swa_dec" | "k_attn_full_dec"
            | "k_attn_prefill" => self.kv(name),
            _ => self.inkling(name),
        }
    }
    fn geometry(&self) -> Result<(u64, u64, u64, u64)> {
        if !(1..=3072).contains(&self.width)
            || !(1..=MATRIX_DIM_MAX).contains(&self.height)
            || !self.width.is_multiple_of(16)
            || !self.height.is_multiple_of(16)
            || !matches!(self.experts, 1 | 128)
            || !matches!(self.parts, 1 | 2)
            || self.flags > 7
        {
            return Err(BackendError::Bounds);
        }
        let w = u64::from(self.width);
        let h = u64::from(self.height);
        let matrices = u64::from(self.experts * self.parts);
        let rows = u64::from(self.batch * self.parts);
        assert!(matrices <= 256);
        assert!(rows <= 2048);
        Ok((w, h, matrices, rows))
    }
    fn rotation(&self, out: bool) -> Result<Signature> {
        let (w, h, m, rows) = self.geometry()?;
        let len = if out { self.height } else { self.width };
        if !matches!(
            self.block,
            1 | 32 | 256 | 384 | 768 | 1024 | 3072 | 320 | 640 | 1280 | 2560
        ) || !len.is_multiple_of(self.block)
        {
            return Err(BackendError::Grid);
        }
        let n = u64::from(len) * rows * 4;
        let io = if self.flags & 1 == 1 {
            (w + h) * 4 * m
        } else {
            4
        };
        assert!(n > 0);
        assert!(io > 0);
        Signature::groups(
            len / self.block,
            self.batch * self.parts,
            256,
            vec![n, n, (w + h) * m / 8, io, 32 * m, 4 * u64::from(self.batch)],
        )
    }
    fn matrix(&self) -> Result<Signature> {
        let (w, h, m, rows) = self.geometry()?;
        if self.length < 2 || self.length > GIB || self.flags & 2 != 0 && !w.is_multiple_of(256) {
            return Err(BackendError::Bounds);
        }
        let rbs = if self.flags & 2 != 0 {
            4 * h * w / 256
        } else {
            4
        };
        assert!(m <= 256);
        assert!(rows > 0);
        let y = if self.batch > 1 && self.parts == 1 && self.experts == 1 {
            self.batch.div_ceil(4)
        } else {
            self.batch * self.parts
        };
        Signature::groups(
            self.height,
            y,
            32,
            vec![
                4 * h * rows,
                4 * w * rows,
                self.length,
                32 * m,
                2 * (w + h) * m / 16,
                4 * m,
                2544,
                rbs,
                4 * u64::from(self.batch),
            ],
        )
    }
}

impl Args {
    fn quant(&self, embed: bool) -> Result<Signature> {
        let (w, h, e, n) = (
            u64::from(self.width),
            u64::from(self.height),
            u64::from(self.experts),
            u64::from(self.batch),
        );
        if !(1..=4608).contains(&w) || !(1..=201024).contains(&h) || !matches!(e, 1 | 128) {
            return Err(BackendError::Bounds);
        }
        let (block, stride) = match self.tag {
            0 => (1, 4),
            1 | 30 => (1, 2),
            6 => (32, 22),
            8 => (32, 34),
            12 => (256, 144),
            14 => (256, 210),
            _ => return Err(BackendError::Binding),
        };
        if !w.is_multiple_of(block) || self.length != w / block * stride {
            return Err(BackendError::Bounds);
        }
        let payload = self.length * h * e;
        if embed {
            if self.width != EMBEDDING || self.height != PADDED_VOCAB || e != 1 {
                return Err(BackendError::Bounds);
            }
            return Signature::groups(
                self.width / 32,
                self.batch,
                32,
                vec![w * n * 4, n * 4, payload],
            );
        }
        Signature::groups(
            self.height,
            self.batch,
            32,
            vec![h * n * 4, w * n * 4, payload, n * 4],
        )
    }
    fn inkling(&self, name: &str) -> Result<Signature> {
        let e = 4 * u64::from(EMBEDDING);
        let w = u64::from(self.width);
        let n = u64::from(self.batch);
        let h = u64::from(self.height);
        match name {
            "k_depth_mix" if (1..=5).contains(&w) && n <= 4 => {
                Signature::groups(1, self.batch, 256, vec![e * n, e * n, e, e, e, e, e])
            }
            "k_rms"
                if matches!(w, 2304 | 128 | 16)
                    && self.tag <= 3
                    && (self.parts == 0 || self.batch.is_multiple_of(self.parts)) =>
            {
                let gain_rows = if self.parts == 0 {
                    n
                } else {
                    u64::from(self.parts)
                };
                Signature::groups(
                    1,
                    self.batch,
                    32,
                    vec![
                        w * n * 4,
                        w * n * 4,
                        if matches!(self.tag, 1 | 3) {
                            4
                        } else {
                            w * gain_rows * 4
                        },
                    ],
                )
            }
            "k_sum" | "k_gate" if w > 0 && w <= 4096 => Signature::groups(
                self.width.div_ceil(32),
                self.batch,
                32,
                vec![w * n * 4, w * n * 4, w * n * 4],
            ),
            "k_copy" if w > 0 && w <= 1048576 => {
                Signature::groups(self.width.div_ceil(32), 1, 32, vec![w * 4, w * 4])
            }
            "k_expand" if matches!(h, 8 | 16) => {
                Signature::groups(72, self.height * self.batch, 32, vec![e * h * n, e * n])
            }
            "k_loop_ctrl" => Signature::groups(72, 1, 32, vec![e, e, e, e, e]),
            "k_concat" => Signature::groups(72, 1, 32, vec![2 * e, e, e]),
            "k_situ_moe_route" => Signature::groups(1, self.batch, 32, vec![64 * n, 512 * n, 512]),
            "k_situ" => Signature::groups(
                36,
                8 * self.batch,
                32,
                vec![8 * 1152 * 4 * n, 8 * 2304 * 4 * n],
            ),
            "k_trellis_moe_comb_dec" => {
                Signature::groups(72, self.batch, 32, vec![e * n, 8 * e * n, 64 * n])
            }
            "k_conv4_kv_clip"
                if matches!(w, 1024 | 2304)
                    && self.flags <= 1
                    && (self.flags == 0 || w == 1024) =>
            {
                Signature::groups(
                    self.width / 32,
                    1,
                    32,
                    vec![w * 4, w * 4, w * 16, w * 4, w * 4, w * 4, 128],
                )
            }
            "k_trellis_head_dense" => Signature::groups(58, 1, 32, vec![58 * 4, e, e * 58]),
            "k_trellis_head_gather" => Signature::groups(
                VOCAB.div_ceil(32),
                1,
                32,
                vec![
                    4 * 200058,
                    4 * 138224,
                    4 * 32544,
                    4 * 29232,
                    4 * 58,
                    4 * 200000,
                    4 * 201024,
                ],
            ),
            "k_softcap" => {
                Signature::groups(VOCAB.div_ceil(32), 1, 32, vec![4 * 200058, 4 * 200058])
            }
            _ => Err(BackendError::Binding),
        }
    }
}

impl Args {
    fn kv(&self, name: &str) -> Result<Signature> {
        let row = u64::from(self.tag);
        if !matches!(row, 68 | 128 | 256) {
            return Err(BackendError::Bounds);
        }
        if name == "k_kv_wht4_pack" {
            return Signature::groups(16, 1, 32, vec![row * 16, 4096, 4096]);
        }
        if !matches!(self.parts, 8 | 40)
            || self.experts >= self.parts
            || self.length == 0
            || self.length > CONTEXT_TOKENS_MAX
            || self.width == 0
            || self.width > self.length.try_into().map_err(|_| BackendError::Bounds)?
            || (self.parts == 40 && u64::from(self.width) > KV_SWA_WINDOW_TOKENS)
            || self.offset > CONTEXT_TOKENS_MAX
            || self.flags > 2
            || (name == "k_attn_sparse") != (self.flags == 2)
        {
            return Err(BackendError::Bounds);
        }
        let rows = row * 16 * u64::from(self.parts);
        let count = u64::from(self.width);
        let prefix = self.offset;
        if self.flags != 0
            && (self.parts != 8
                || self.height == 0
                || u64::from(self.height) > (count + prefix).div_ceil(SPARSE_PAGE_TOKENS))
        {
            return Err(BackendError::Bounds);
        }
        let selected = if self.flags != 0 {
            4 * 8 * u64::from(self.height)
        } else {
            4
        };
        let mut sizes = vec![
            12288,
            12288,
            1536,
            65536,
            96,
            rows * count,
            (prefix * rows).max(4),
            selected,
        ];
        if self.flags == 2 {
            sizes.push(24 * 130 * 4)
        }
        // One group per head. Long dense and multi-page sparse histories use eight
        // independent partial softmax reductions.
        let threads = if self.flags == 2
            || (self.flags == 1 && self.height >= 2)
            || (self.flags == 0 && prefix + count >= 128)
        {
            256
        } else {
            32
        };
        Signature::groups(24, 1, threads, sizes)
    }
}

impl Args {
    fn sparse(&self, name: &str) -> Result<Signature> {
        let max = CONTEXT_TOKENS_MAX / SPARSE_PAGE_TOKENS;
        let (prefix, tail) = (u64::from(self.parts), u64::from(self.block));
        let end = u64::from(self.width);
        let k = u64::from(self.experts);
        let clusters = u64::from(self.param[0]);
        if self.length > CONTEXT_TOKENS_MAX
            || prefix + tail > max
            || end > prefix + tail
            || self.flags > 1
            || !(1..=SPARSE_TOP_K_PAGES_MAX).contains(&self.experts)
            || end < 2 + k
            || self.length.saturating_sub(KV_SWA_WINDOW_TOKENS) / SPARSE_PAGE_TOKENS != end
            || self.length.div_ceil(SPARSE_PAGE_TOKENS) - end + 2 + k != u64::from(self.height)
            || clusters > u64::from(EMEANS_CLUSTERS_MAX)
            || self.param[1] > EMEANS_NPROBE_MAX
            || self.param[1] > self.param[0]
            || (clusters > 0) != (self.param[1] > 0)
        {
            return Err(BackendError::Bounds);
        }
        let stride = if name == "k_sparse_background" {
            CENTROID_BYTES * 8
        } else {
            card_bytes(self.flags == 1, clusters > 0) * 8
        };
        let a = (prefix * stride).max(4);
        let b = (tail * stride).max(4);
        let split = 8 * 8 * k * u64::from(SPARSE_SPLITS);
        let sel = 8 * 4 * u64::from(self.height);
        let scores = 8 * end * 4;
        assert!(end > 0);
        assert!(sel >= 8 * 4 * k);
        match name {
            "k_sparse_score_pages" => Signature::groups(
                self.width,
                8,
                32,
                vec![scores, 12288, a, b, (8 * 4 * clusters).max(4)],
            ),
            "k_sparse_split" => Signature::groups(SPARSE_SPLITS, 8, 32, vec![split, scores]),
            "k_sparse_top" => Signature::groups(1, 8, 32, vec![sel, split]),
            "k_sparse_background" if self.flags == 1 => {
                Signature::groups(1, 24, 256, vec![24 * 130 * 4, 12288, a, b, sel, 96])
            }
            "k_emeans_ivf" if clusters > 0 => {
                Signature::groups(1, 8, 256, vec![8 * 4 * clusters, 12288, 8 * 512 * clusters])
            }
            _ => Err(BackendError::Binding),
        }
    }
}

impl Args {
    fn slab(&self, name: &str) -> Result<Signature> {
        let n = u64::from(self.width);
        let cap = u64::from(self.height);
        let row = u64::from(self.tag);
        let v3 = self.flags & 2 != 0;
        let pin = u64::from(SLAB_RESERVED_PAGES);
        let pages = self.length.div_ceil(SPARSE_PAGE_TOKENS);
        let boundary = self.length.saturating_sub(KV_SWA_WINDOW_TOKENS) / SPARSE_PAGE_TOKENS;
        let far = if boundary > u64::from(SPARSE_PIN_HEADER_PAGES) {
            let pinned = u64::from(SPARSE_PIN_HEADER_PAGES) + (pages - boundary);
            n.saturating_sub(pinned)
        } else {
            0
        };
        if self.length > CONTEXT_TOKENS_MAX
            || self.offset == 0
            || self.offset >= self.length
            || !(SLAB_PAGES_MIN + SLAB_RESERVED_PAGES..=SLAB_PAGES_MAX + SLAB_RESERVED_PAGES)
                .contains(&self.height)
            || n == 0
            || n > cap
            || n > pages
            || far > cap - pin
            || self.width > SPARSE_TOP_K_PAGES_MAX + 11
            || self.flags > 7
            || self.flags & 1 == 0 && n != pages
            || self.experts >= 8
            || !matches!(row, 68 | 128 | 256)
            || v3 && row != 68
        {
            return Err(BackendError::Bounds);
        }
        let slab =
            8 * 128 * (pin * 2 * row + (cap - pin) * (row + if v3 { U3_ROW_BYTES } else { row }));
        let plan = 8 * 8 * (n + cap);
        let selected = if self.flags & 1 != 0 { 8 * 4 * n } else { 4 };
        let tags = 8 * 8 * cap;
        assert!(slab > 0);
        assert!(plan > tags);
        match name {
            "k_slab_plan" => Signature::groups(1, 8, 32, vec![plan, selected, tags]),
            "k_slab_gather_wht4" => {
                let heads = self.param[0];
                if heads > 8 || self.param[1] > 8 - heads || heads == 0 && self.param[1] != 0 {
                    return Err(BackendError::Bounds);
                }
                let (count, src) = if heads == 0 {
                    (8, self.offset * 128 * row)
                } else {
                    (heads, u64::from(heads) * n * 128 * 2 * row)
                };
                Signature::groups(self.width, count, 128, vec![slab, plan, src])
            }
            "k_attn_sparse_paged" => Signature::groups(
                1,
                24,
                256,
                vec![
                    12288,
                    12288,
                    1536,
                    65536,
                    96,
                    (self.length - self.offset) * 128 * row,
                    plan,
                    slab,
                    if self.flags & 4 != 0 { 24 * 130 * 4 } else { 4 },
                ],
            ),
            _ => Err(BackendError::Binding),
        }
    }
}

impl Args {
    fn tiled(&self, name: &str) -> Result<Signature> {
        let (w, h, b) = (
            u64::from(self.width),
            u64::from(self.height),
            u64::from(self.batch),
        );
        if !w.is_multiple_of(16)
            || !h.is_multiple_of(16)
            || w == 0
            || h == 0
            || h > 3072
            || w > 3072
        {
            return Err(BackendError::Bounds);
        }
        let tiles = self.height / 16;
        let shape = match name {
            "k_trellis_gemm_f16" if b.is_multiple_of(8) => {
                return Signature::groups(
                    tiles,
                    self.batch / 8,
                    32,
                    vec![h * b * 4, w * b * 4, w * h * 2],
                );
            }
            "k_trellis_wdec_fp16" if self.experts == 1 && self.parts == 1 => {
                self.matrix()?;
                return Signature::groups(
                    self.height,
                    1,
                    32,
                    vec![
                        w * h * 2,
                        self.length,
                        32,
                        2 * (w + h) / 16,
                        4,
                        2544,
                        if self.flags & 2 == 0 { 4 } else { w * h / 64 },
                    ],
                );
            }
            "k_trellis_mm_moe_tiled" if self.experts == 128 => self.matrix()?,
            "k_q4k_gemm_prefill" if self.parts == 1 => self.quant(false)?,
            _ => return Err(BackendError::Binding),
        };
        let rows = if self.experts == 1 {
            self.batch.div_ceil(8)
        } else {
            self.batch * self.parts
        };
        assert!(rows > 0);
        assert!(tiles > 0);
        Ok(Signature {
            grid: [tiles * 32, rows, 1],
            ..shape
        })
    }
}

impl Args {
    /// Neutrino-2 projections. `tag` holds the code width of a dense matrix (3, 4 or 5 bits)
    /// or 8 for the output trellis, and `block` holds the Hadamard order of a rotation.
    fn fv51(&self, name: &str) -> Result<Signature> {
        let n = u64::from(self.batch);
        let (w, h) = (u64::from(self.width), u64::from(self.height));
        let vocab = u64::from(VOCAB);
        let [e4, e3, tail, plain] = FV51_EMBED_ROWS.map(u64::from);
        match name {
            "k_fv51_rot"
                if matches!((self.height, self.block), (9, 256 | 128) | (3, 1024))
                    && self.width == self.height * self.block =>
            {
                let row = 4 * w;
                Signature::groups(1, self.batch, 256, vec![row * n, row * n, row, 4 * h * h])
            }
            "k_fv51_mm_b1" if self.batch == 1 => self.fv51_dense(1),
            "k_fv51_mm_tiled" => self.fv51_dense(FV51_SHARED_ROWS),
            "k_fv51_moe" => self.fv51_experts(),
            "k_fv51_embed" => Signature::groups(
                1,
                self.batch,
                256,
                vec![
                    4 * 2304 * n,
                    4 * n,
                    vocab,
                    4 * vocab,
                    e4 * 1152,
                    e4 * 36,
                    e3 * 864,
                    e3 * 36,
                    tail * 504,
                    tail * 2,
                    plain * 4 * 2304,
                    FV51_LUT_BYTES,
                    4 * 2304,
                    4 * 81,
                ],
            ),
            "k_fv51_gather" => Signature::groups(
                VOCAB.div_ceil(32),
                1,
                32,
                vec![4 * vocab, 4 * vocab, 4 * vocab],
            ),
            _ => Err(BackendError::Binding),
        }
    }
    fn fv51_dense(&self, shared: u32) -> Result<Signature> {
        // Bits per weight in quarters, and weights that share one scale.
        let (quarter_bits, group) = match self.tag {
            3 => (12, 128),
            4 => (16, 128),
            5 => (20, 64),
            8 => (8, 0),
            _ => return Err(BackendError::Binding),
        };
        let cyclic = self.tag != 8 || self.width.is_multiple_of(576);
        if !matches!(self.width, 2304 | 3072)
            || self.height == 0
            || self.height > PADDED_VOCAB
            || !self.height.is_multiple_of(FV51_TILE_ROWS)
            || !cyclic
        {
            return Err(BackendError::Bounds);
        }
        let (w, h) = (u64::from(self.width), u64::from(self.height));
        let n = u64::from(self.batch);
        let scales = h * w.checked_div(group).unwrap_or(1);
        assert!(shared > 0);
        assert!(scales >= h);
        Signature::groups(
            self.height / FV51_TILE_ROWS,
            self.batch.div_ceil(shared),
            32,
            vec![
                4 * h * n,
                4 * w * n,
                w * h * quarter_bits / 32,
                2 * scales,
                FV51_LUT_BYTES,
            ],
        )
    }
    /// One group per 32 output rows and routed slot. Bit 0 of `flags` shares one input row
    /// between the eight slots of a token.
    fn fv51_experts(&self) -> Result<Signature> {
        let stage = self.param[0];
        let width = if stage == 0 { EMBEDDING } else { EXPERT_DIM };
        let (w, h) = (u64::from(width), u64::from(EMBEDDING));
        let experts = u64::from(EXPERTS);
        // The lowest and highest rate bound every valid payload.
        let sizes = [FV51_RATE_MIN, FV51_RATE_MAX].map(|r| experts * h * w * u64::from(r) / 32);
        if stage > 1
            || self.width != width
            || self.height != EMBEDDING
            || self.experts != EXPERTS
            || self.flags > 1
            || !self.batch.is_multiple_of(ACTIVE_EXPERTS)
            || !(sizes[0]..=sizes[1]).contains(&self.length)
        {
            return Err(BackendError::Bounds);
        }
        let n = u64::from(self.batch);
        let rows = if self.flags == 1 {
            n / u64::from(ACTIVE_EXPERTS)
        } else {
            n
        };
        assert!(rows > 0);
        assert!(sizes[0] < sizes[1]);
        Signature::groups(
            EMBEDDING / FV51_TILE_ROWS,
            self.batch,
            32,
            vec![
                4 * h * n,
                4 * w * rows,
                self.length,
                2 * experts * h,
                16 * experts,
                FV51_LUT_BYTES,
                4 * n,
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slab_rejects_far_page_capacity_off_by_one() {
        // length = 10240 (multiple of 128): pages = 80, boundary = 72, pinned = 2 + 8 = 10.
        // slab_pages = 64 -> cap = 75 (64 far slots + 11 reserved).
        let base = Args {
            batch: 1,
            width: 75, // 10 pinned + 65 far pages -> overflows 64 far slots
            height: SLAB_PAGES_MIN + SLAB_RESERVED_PAGES,
            tag: 68,
            flags: 1,
            length: 10_240,
            offset: 10_112,
            ..Default::default()
        };
        assert_eq!(
            base.signature("k_slab_plan").err(),
            Some(BackendError::Bounds)
        );

        // 10 pinned + 64 far pages = 74 fits in 64 far slots.
        let ok = Args { width: 74, ..base };
        assert!(ok.signature("k_slab_plan").is_ok());

        // length = 10241 (non-multiple of 128): pages = 81, boundary = 72, pinned = 2 + 9 = 11.
        // 11 pinned + 64 far pages = 75 fits; 76 rejected.
        let partial_ok = Args {
            width: 75,
            length: 10_241,
            ..base
        };
        assert!(partial_ok.signature("k_slab_plan").is_ok());
        assert_eq!(
            Args {
                width: 76,
                ..partial_ok
            }
            .signature("k_slab_plan")
            .err(),
            Some(BackendError::Bounds)
        );

        // Short context (length = 2): boundary = 0, every page is pinned (far = 0).
        let short = Args {
            batch: 1,
            width: 1,
            height: 75,
            tag: 128,
            flags: 0,
            length: 2,
            offset: 1,
            ..Default::default()
        };
        assert!(short.signature("k_slab_plan").is_ok());

        // Unselected mode (flags = 0) at exact multiple of 128: pages = 80 -> 70 far > 69 far slots.
        let dense_overflow = Args {
            batch: 1,
            width: 80,
            height: 80,
            tag: 68,
            flags: 0,
            length: 10_240,
            offset: 10_112,
            ..Default::default()
        };
        assert_eq!(
            dense_overflow.signature("k_slab_plan").err(),
            Some(BackendError::Bounds)
        );
    }

    #[test]
    fn optimized_kernel_signatures_match_grid_contracts() {
        // project_shared dense trellis batch launches div_ceil(4) groups on Y.
        let trellis = Args {
            width: 2304,
            height: 3072,
            batch: 7,
            parts: 1,
            experts: 1,
            length: 4 * MIB,
            ..Default::default()
        };
        let sig = trellis.signature("k_trellis_mm_dec_grp").unwrap();
        assert_eq!(sig.grid, [3072 * 32, 2, 1]);
        assert_eq!(sig.threads, [32, 1, 1]);

        // Batched elementwise kernels accept batch > 1 and shared k_rms gain via parts.
        let rms_shared = Args {
            width: EMBEDDING,
            batch: 16,
            parts: 1,
            tag: 0,
            ..Default::default()
        };
        let rms_sig = rms_shared.signature("k_rms").unwrap();
        assert_eq!(rms_sig.grid, [32, 16, 1]);
        assert_eq!(rms_sig.bytes[2], 4 * u64::from(EMBEDDING));
        assert!(
            Args {
                parts: 3,
                ..rms_shared
            }
            .signature("k_rms")
            .is_err()
        );

        let situ = Args {
            batch: 16,
            ..Default::default()
        };
        let situ_sig = situ.signature("k_situ").unwrap();
        assert_eq!(situ_sig.grid, [36 * 32, 8 * 16, 1]);

        // 8-simdgroup parallel sparse, paged, background, and IVF kernels.
        let sparse = Args {
            batch: 1,
            width: 12,
            height: 21,
            experts: 10,
            parts: 12,
            block: 0,
            flags: 1,
            length: 20 * 128 + 1,
            param: [64, 4, 0, 0],
            ..Default::default()
        };
        assert_eq!(
            sparse.signature("k_sparse_background").unwrap().threads,
            [256, 1, 1]
        );
        assert_eq!(
            sparse.signature("k_emeans_ivf").unwrap().threads,
            [256, 1, 1]
        );
        let paged = Args {
            batch: 1,
            width: 1,
            height: 75,
            tag: 68,
            length: 2,
            offset: 1,
            ..Default::default()
        };
        assert_eq!(
            paged.signature("k_attn_sparse_paged").unwrap().threads,
            [256, 1, 1]
        );
    }

    #[test]
    fn fv51_dense_footprints_follow_the_code_width() {
        let base = Args {
            width: 2304,
            height: 1024,
            batch: 1,
            tag: 4,
            ..Default::default()
        };
        let sig = base.signature("k_fv51_mm_b1").unwrap();
        assert_eq!(sig.grid, [32 * 32, 1, 1]);
        assert_eq!(sig.bytes[2..5], [1_179_648, 36_864, 4096]);
        let five = Args { tag: 5, ..base }.signature("k_fv51_mm_b1").unwrap();
        assert_eq!(five.bytes[2..4], [1_474_560, 73_728]);
        let head = |tag, height| {
            Args {
                tag,
                height,
                ..base
            }
            .signature("k_fv51_mm_b1")
            .unwrap()
        };
        assert_eq!(head(3, 65_536).bytes[2..4], [56_623_104, 2_359_296]);
        assert_eq!(head(8, 101_696).bytes[2..4], [58_576_896, 203_392]);
        for (batch, groups) in [(1, 1), (8, 1), (9, 2), (16, 2)] {
            let sig = Args { batch, ..base }.signature("k_fv51_mm_tiled").unwrap();
            assert_eq!(sig.grid[1], groups);
        }
        for bad in [
            Args { batch: 2, ..base },
            Args { tag: 6, ..base },
            Args {
                width: 2300,
                ..base
            },
            Args { height: 0, ..base },
            Args {
                height: 1040,
                ..base
            },
            Args {
                height: PADDED_VOCAB + 32,
                ..base
            },
            Args {
                width: 3072,
                tag: 8,
                ..base
            },
        ] {
            assert!(bad.signature("k_fv51_mm_b1").is_err(), "{bad:?}");
        }
    }

    #[test]
    fn fv51_routed_and_rotated_footprints_are_exact() {
        let lowest = 128 * 2304 * 2304 / 8;
        let base = Args {
            width: 2304,
            height: 2304,
            batch: 16,
            experts: 128,
            flags: 1,
            length: lowest,
            ..Default::default()
        };
        let sig = base.signature("k_fv51_moe").unwrap();
        assert_eq!(sig.grid, [72 * 32, 16, 1]);
        assert_eq!(sig.bytes[1], 2 * 4 * 2304);
        let own = Args { flags: 0, ..base }.signature("k_fv51_moe").unwrap();
        assert_eq!(own.bytes[1], 16 * 4 * 2304);
        for bad in [
            Args {
                length: lowest - 1,
                ..base
            },
            Args {
                length: 2 * lowest + 1,
                ..base
            },
            Args { batch: 9, ..base },
            Args { flags: 2, ..base },
            Args { experts: 1, ..base },
            Args {
                param: [1, 0, 0, 0],
                ..base
            },
            Args {
                param: [2, 0, 0, 0],
                ..base
            },
        ] {
            assert!(bad.signature("k_fv51_moe").is_err(), "{bad:?}");
        }
        let rot = |height, block| Args {
            width: height * block,
            height,
            block,
            batch: 1,
            ..Default::default()
        };
        for (n, k) in [(9, 256), (9, 128), (3, 1024)] {
            let sig = rot(n, k).signature("k_fv51_rot").unwrap();
            assert_eq!(sig.bytes[3], 4 * u64::from(n * n));
            assert_eq!(sig.bytes[0], 4 * u64::from(n * k));
        }
        assert!(rot(3, 256).signature("k_fv51_rot").is_err());
        let narrow = Args {
            width: 256,
            ..rot(9, 256)
        };
        assert!(narrow.signature("k_fv51_rot").is_err());
    }
}
