//! Inkling text boundary. The tokenizer takes borrowed GGUF metadata through core
//! types or a `tokenizer.json` file. It then owns compact token bytes and pair ranks, so the
//! mapping can be released.
#![forbid(unsafe_code)]
mod chat_codec;
mod tokenizer;
mod tokenizer_json;
pub use chat_codec::*;
pub use tokenizer::{Tokenizer, Utf8Stream};

/// Redacted tokenizer and chat errors, safe for diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Vocabulary,
    Control,
    Merge,
    Limit,
    Token,
    Unicode,
    Role,
    Tool,
    Framing,
    Effort,
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "text error: {self:?}")
    }
}
impl std::error::Error for Error {}
type Result<T> = std::result::Result<T, Error>;
