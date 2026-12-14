//! Checked GGUF, IKV and router decoding. All offsets refer to logical file bytes.
#![forbid(unsafe_code)]
mod cursor;
mod gguf;
mod metadata;
mod trellis_meta;
pub use gguf::*;
pub use trellis_meta::TrellisTile;

/// File errors carry no local paths or strings from an untrusted file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Magic,
    Version,
    Limit,
    Truncated,
    Overflow,
    Alignment,
    Overlap,
    Duplicate,
    Encoding,
    Missing,
    Geometry,
    Type,
    Shape,
    Trellis,
    Rate,
    Tokenizer,
    Integrity,
    Provenance,
    Io,
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "invalid format: {self:?}")
    }
}
impl std::error::Error for Error {}
type Result<T> = std::result::Result<T, Error>;
impl From<std::num::TryFromIntError> for Error {
    fn from(_: std::num::TryFromIntError) -> Self {
        Self::Overflow
    }
}
pub mod ikv;
pub mod irx;
