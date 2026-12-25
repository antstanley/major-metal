//! IKV1 profile detailed in page 04. Files are never cast to native structs.
use crate::{
    Error, Result,
    cursor::{Cursor, align},
};
use major_metal_core::{limits::*, *};
use std::io::{Seek, SeekFrom, Write};
pub const HEADER_SIZE: usize = 4096;
const MAGIC: &[u8; 8] = b"IKV1\0\0\0\0";
const LAYOUT: &[u8; 8] = b"MMKV0001";
const HASH_AT: usize = 48;
const FNV_OFFSET: u64 = 14695981039346656037;
const FNV_PRIME: u64 = 1099511628211;

/// Digest over an entire immutable GGUF or cartridge, including zero padding.
pub fn digest(bytes: &[u8]) -> [u8; 32] {
    *blake3::hash(bytes).as_bytes()
}
/// Domain label of a fingerprint that covers two files.
const PAIR_LABEL: &[u8; 19] = b"major-metal/fv51/1\0";
/// Identify the vocabulary and weights of a model. A GGUF holds both, so its own digest is
/// enough. Otherwise `vocabulary` is the digest of the separate vocabulary file.
#[must_use]
pub fn source_digest(weights: &[u8], vocabulary: Option<&[u8; 32]>) -> [u8; 32] {
    let weights = digest(weights);
    let Some(vocabulary) = vocabulary else {
        return weights;
    };
    let mut pair = [0; 83];
    pair[..19].copy_from_slice(PAIR_LABEL);
    pair[19..51].copy_from_slice(&weights);
    pair[51..].copy_from_slice(vocabulary);
    assert_eq!(pair[18], 0);
    assert_ne!(weights, [0; 32]);
    digest(&pair)
}
fn fnv(mut state: u64, bytes: &[u8]) -> u64 {
    for &x in bytes {
        state = (state ^ u64::from(x)).wrapping_mul(FNV_PRIME)
    }
    state
}
#[derive(Debug, Clone)]
pub struct IkvCartridgeHeader {
    pub id: CartridgeId,
    pub kv_mode: KvMode,
    pub n_tokens: Tokens,
    pub swa_len: Tokens,
    pub bos_stripped: u32,
    pub content_hash_u64: u64,
    pub kv_full_off: Bytes,
    pub kv_swa_off: Bytes,
    pub cs_off: Bytes,
    pub toks_off: Bytes,
    pub label: String,
}
/// Provenance is part of the binary profile, separate from the runtime header.
#[derive(Debug, Clone)]
pub struct Ikv {
    header: IkvCartridgeHeader,
    source: [u8; 32],
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Section {
    Full,
    Swa,
    Convolution,
    Tokens,
}

impl Ikv {
    pub fn header(&self) -> &IkvCartridgeHeader {
        &self.header
    }
    pub fn new(
        mode: KvMode,
        n: Tokens,
        swa: Tokens,
        strip: u32,
        label: &str,
        source: [u8; 32],
    ) -> Result<Self> {
        if label.trim().is_empty()
            || label.len() as u64 > IKV_LABEL_BYTES_MAX
            || label.chars().any(char::is_control)
        {
            return Err(Error::Encoding);
        }
        if !(1..=CONTEXT_TOKENS_MAX).contains(&n.0)
            || swa.0 > n.0.min(KV_SWA_WINDOW_TOKENS)
            || strip > IKV_BOS_STRIP_MAX
            || n.0 + u64::from(strip) > CONTEXT_TOKENS_MAX
        {
            return Err(Error::Geometry);
        }
        if source == [0; 32] {
            return Err(Error::Provenance);
        }
        let stride = 16 * mode.row_bytes();
        let swa_off = align(IKV_HEADER_BYTES + n.0 * 8 * stride, IKV_HEADER_BYTES)?;
        let cs = align(swa_off + swa.0 * 40 * stride, IKV_HEADER_BYTES)?;
        let toks = align(cs + 3 * CONV_FRAME_BYTES, IKV_HEADER_BYTES)?;
        assert!(cs >= swa_off);
        assert!(toks > cs);
        Ok(Self {
            header: IkvCartridgeHeader {
                id: CartridgeId::generate(&SystemIds),
                kv_mode: mode,
                n_tokens: n,
                swa_len: swa,
                bos_stripped: strip,
                content_hash_u64: 0,
                kv_full_off: Bytes(IKV_HEADER_BYTES),
                kv_swa_off: Bytes(swa_off),
                cs_off: Bytes(cs),
                toks_off: Bytes(toks),
                label: label.into(),
            },
            source,
        })
    }
    pub fn check_source(&self, expected: &[u8; 32]) -> Result<()> {
        if expected != &self.source {
            return Err(Error::Provenance);
        }
        assert_ne!(self.source, [0; 32]);
        assert_eq!(&self.source, expected);
        Ok(())
    }
    pub fn file_size(&self) -> Bytes {
        Bytes(self.header.toks_off.0 + self.header.n_tokens.0 * 4)
    }
    fn history_padding(&self) -> u64 {
        // The causal ring can still hold stripped BOS inputs for a short prefix.
        let rows = 3u64.saturating_sub(self.header.n_tokens.0);
        assert!(rows < 3);
        rows * CONV_FRAME_BYTES
    }
    pub fn sections(&self) -> [(Section, Bytes, u64); 4] {
        let h = &self.header;
        let stride = 16 * h.kv_mode.row_bytes();
        [
            (Section::Full, h.kv_full_off, 8 * stride * h.n_tokens.0),
            (Section::Swa, h.kv_swa_off, 40 * stride * h.swa_len.0),
            (Section::Convolution, h.cs_off, 3 * CONV_FRAME_BYTES),
            (Section::Tokens, h.toks_off, h.n_tokens.0 * 4),
        ]
    }
    fn bytes(&self) -> Result<[u8; HEADER_SIZE]> {
        let mut data = [0; HEADER_SIZE];
        let h = &self.header;
        let mut w = &mut data[..];
        w.write_all(MAGIC).map_err(|_| Error::Io)?;
        let mode: u32 = match h.kv_mode {
            KvMode::Fp16 => 0,
            KvMode::Kv8 => 1,
            KvMode::WhtKv4 => 2,
        };
        for x in [1, mode] {
            w.write_all(&x.to_le_bytes()).map_err(|_| Error::Io)?;
        }
        w.write_all(&h.n_tokens.0.to_le_bytes())
            .map_err(|_| Error::Io)?;
        for x in [
            u32::try_from(h.swa_len.0)?,
            h.bos_stripped,
            SWA_SLOTS,
            GLOBAL_SLOTS,
            u32::try_from(h.kv_mode.row_bytes())?,
            u32::try_from(h.label.len())?,
        ] {
            w.write_all(&x.to_le_bytes()).map_err(|_| Error::Io)?;
        }
        assert_eq!(w.len(), HEADER_SIZE - HASH_AT);
        for x in [
            h.content_hash_u64,
            h.kv_full_off.0,
            h.kv_swa_off.0,
            h.cs_off.0,
            h.toks_off.0,
        ] {
            w.write_all(&x.to_le_bytes()).map_err(|_| Error::Io)?;
        }
        assert_eq!(w.len(), HEADER_SIZE - 88);
        if h.label.len() as u64 > IKV_LABEL_BYTES_MAX {
            return Err(Error::Encoding);
        }
        w[..h.label.len()].copy_from_slice(h.label.as_bytes());
        data[344..352].copy_from_slice(LAYOUT);
        data[352..384].copy_from_slice(&self.source);
        Ok(data)
    }
    /// Only establishes layout. Never treat this as verification of the payload.
    pub fn parse_header(data: &[u8], file_size: Bytes) -> Result<Self> {
        let mut c = Cursor { data, at: 0 };
        if c.take(8)? != MAGIC {
            return Err(Error::Magic);
        }
        if c.u32()? != 1 {
            return Err(Error::Version);
        }
        let mode = match c.u32()? {
            0 => KvMode::Fp16,
            1 => KvMode::Kv8,
            2 => KvMode::WhtKv4,
            _ => return Err(Error::Type),
        };
        let n = Tokens(c.u64()?);
        let swa = Tokens(u64::from(c.u32()?));
        let strip = c.u32()?;
        if c.u32()? != SWA_SLOTS
            || c.u32()? != GLOBAL_SLOTS
            || u64::from(c.u32()?) != mode.row_bytes()
        {
            return Err(Error::Geometry);
        }
        let len = u64::from(c.u32()?);
        if len > IKV_LABEL_BYTES_MAX {
            return Err(Error::Encoding);
        }
        let hash = c.u64()?;
        c.take(32)?;
        let label = str::from_utf8(c.take(len)?).map_err(|_| Error::Encoding)?;
        c.at = 344;
        if c.take(8)? != LAYOUT {
            return Err(Error::Provenance);
        }
        let mut layout = Self::new(mode, n, swa, strip, label, c.bytes()?)?;
        layout.header.content_hash_u64 = hash;
        // Canonical offsets cover alignment, order, zero reserved bytes and non-overlap.
        if file_size != layout.file_size() {
            return Err(Error::Truncated);
        }
        if data.get(..HEADER_SIZE) != Some(&layout.bytes()?[..]) {
            return Err(Error::Alignment);
        }
        assert!(layout.header.kv_swa_off < layout.header.toks_off);
        assert_eq!(layout.header.n_tokens, n);
        Ok(layout)
    }
    /// Callback fills one bounded slice at a section-relative offset.
    pub fn write<W: Write + Seek>(
        &self,
        output: &mut W,
        mut fill: impl FnMut(Section, u64, &mut [u8]) -> Result<()>,
    ) -> Result<()> {
        let mut bytes = self.bytes()?;
        bytes[HASH_AT..HASH_AT + 8].fill(0);
        Self::parse_header(&bytes, self.file_size())?;
        let mut hash = fnv(FNV_OFFSET, &bytes);
        output.rewind().map_err(|_| Error::Io)?;
        output.write_all(&bytes).map_err(|_| Error::Io)?;
        let mut at = IKV_HEADER_BYTES;
        let mut scratch = vec![0; usize::try_from(MIB)?];
        for (part, off, size) in self.sections() {
            let pad = usize::try_from(off.0 - at)?;
            assert!(pad < HEADER_SIZE);
            scratch[..pad].fill(0);
            output.write_all(&scratch[..pad]).map_err(|_| Error::Io)?;
            hash = fnv(hash, &scratch[..pad]);
            for start in (0..size).step_by(scratch.len()) {
                let end = usize::try_from((size - start).min(scratch.len() as u64))?;
                let dest = &mut scratch[..end];
                fill(part, start, dest)?;
                if part == Section::Convolution {
                    let missing = self.history_padding().saturating_sub(start).min(end as u64);
                    dest[..usize::try_from(missing)?].fill(0);
                }
                hash = fnv(hash, dest);
                output.write_all(dest).map_err(|_| Error::Io)?;
            }
            at = off.0 + size;
        }
        assert_eq!(at, self.file_size().0);
        output
            .seek(SeekFrom::Start(HASH_AT as u64))
            .map_err(|_| Error::Io)?;
        output
            .write_all(&hash.to_le_bytes())
            .map_err(|_| Error::Io)?;
        output.flush().map_err(|_| Error::Io)
    }
    /// Verify layout, FNV integrity, history padding, and token bounds without
    /// computing an unused BLAKE3 digest.
    pub fn verify(data: &[u8], source: &[u8; 32]) -> Result<Self> {
        let mut verifier =
            IkvVerifier::start_without_digest(data, Bytes(data.len() as u64), source)?;
        verifier.update(&data[HEADER_SIZE..])?;
        verifier.finish(None)
    }
    /// Verify the cartridge and compute its whole-file BLAKE3 digest in one pass.
    pub fn verify_with_digest(data: &[u8], source: &[u8; 32]) -> Result<(Self, [u8; 32])> {
        let mut verifier = IkvVerifier::start(data, Bytes(data.len() as u64), source)?;
        verifier.update(&data[HEADER_SIZE..])?;
        verifier.finish_with_digest()
    }
}

/// Incremental integrity check for a single pinned reader. The token ID tail
/// can start anywhere in a read, including across an unaligned short slice.
pub struct IkvVerifier {
    layout: Ikv,
    hash: u64,
    blake: Option<blake3::Hasher>,
    at: u64,
    token: [u8; 4],
}
impl IkvVerifier {
    fn start_inner(
        header: &[u8],
        length: Bytes,
        source: &[u8; 32],
        compute_digest: bool,
    ) -> Result<Self> {
        let layout = Ikv::parse_header(header, length)?;
        layout.check_source(source)?;
        let blake = if compute_digest {
            let mut hasher = blake3::Hasher::new();
            hasher.update(&header[..HEADER_SIZE]);
            Some(hasher)
        } else {
            None
        };
        let mut bytes = layout.bytes()?;
        bytes[HASH_AT..HASH_AT + 8].fill(0);
        assert_eq!(layout.file_size(), length);
        assert!(length.0 > IKV_HEADER_BYTES);
        Ok(Self {
            layout,
            hash: fnv(FNV_OFFSET, &bytes),
            blake,
            at: IKV_HEADER_BYTES,
            token: [0; 4],
        })
    }
    /// Start incremental verification while also computing the whole-file BLAKE3 digest.
    pub fn start(header: &[u8], length: Bytes, source: &[u8; 32]) -> Result<Self> {
        Self::start_inner(header, length, source, true)
    }
    /// Start incremental verification without hashing the payload with BLAKE3.
    pub fn start_without_digest(header: &[u8], length: Bytes, source: &[u8; 32]) -> Result<Self> {
        Self::start_inner(header, length, source, false)
    }
    pub fn update(&mut self, bytes: &[u8]) -> Result<()> {
        let size = self.layout.file_size();
        let range = Bytes(self.at)
            .range(Bytes(bytes.len() as u64), size)
            .map_err(|_| Error::Truncated)?;
        let start = self.layout.header.cs_off.0;
        let end = start + self.layout.history_padding();
        let lo = start.saturating_sub(self.at).min(bytes.len() as u64);
        let hi = end.saturating_sub(self.at).min(bytes.len() as u64);
        if bytes[usize::try_from(lo)?..usize::try_from(hi)?]
            .iter()
            .any(|&b| b != 0)
        {
            return Err(Error::Integrity);
        }
        let tail = self.layout.header.toks_off.0.saturating_sub(self.at);
        if tail < bytes.len() as u64 {
            for (pos, &b) in bytes.iter().enumerate().skip(usize::try_from(tail)?) {
                let i = (range.start + pos) % 4;
                self.token[i] = b;
                if i == 3 && u32::from_le_bytes(self.token) >= VOCAB {
                    return Err(Error::Tokenizer);
                }
            }
        }
        self.hash = fnv(self.hash, bytes);
        if let Some(blake) = &mut self.blake {
            blake.update(bytes);
        }
        self.at = range.end as u64;
        assert!(self.at <= size.0);
        assert_eq!(range.len(), bytes.len());
        Ok(())
    }
    pub fn finish(self, expected: Option<[u8; 32]>) -> Result<Ikv> {
        if self.at != self.layout.file_size().0 || self.hash != self.layout.header.content_hash_u64
        {
            return Err(Error::Integrity);
        }
        if let Some(expected_digest) = expected {
            let blake = self.blake.ok_or(Error::Integrity)?;
            if expected_digest != *blake.finalize().as_bytes() {
                return Err(Error::Integrity);
            }
        }
        assert!(self.at > IKV_HEADER_BYTES);
        assert_eq!(self.hash, self.layout.header.content_hash_u64);
        Ok(self.layout)
    }
    /// Finalize verification and return the computed whole-file BLAKE3 digest.
    pub fn finish_with_digest(self) -> Result<(Ikv, [u8; 32])> {
        if self.at != self.layout.file_size().0 || self.hash != self.layout.header.content_hash_u64
        {
            return Err(Error::Integrity);
        }
        let blake = self.blake.ok_or(Error::Integrity)?;
        let hash = *blake.finalize().as_bytes();
        assert!(self.at > IKV_HEADER_BYTES);
        assert_eq!(self.hash, self.layout.header.content_hash_u64);
        Ok((self.layout, hash))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_digest_covers_a_separate_vocabulary() {
        assert_eq!(source_digest(b"weights", None), digest(b"weights"));
        let (a, b) = (digest(b"vocabulary"), digest(b"other"));
        let pair = source_digest(b"weights", Some(&a));
        assert_ne!(pair, digest(b"weights"));
        assert_ne!(pair, source_digest(b"weights", Some(&b)));
        assert_ne!(pair, source_digest(b"changed", Some(&a)));
        let joined = [PAIR_LABEL.as_slice(), &digest(b"weights"), &a].concat();
        assert_eq!(joined.len(), 83);
        assert_eq!(pair, digest(&joined));
    }
}
