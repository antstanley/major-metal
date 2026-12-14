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
            _ => Err(BackendError::Binding),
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
        Signature::groups(
            self.height,
            self.batch * self.parts,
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
