//! Device-independent scheduler, weighted inference, KV cache and retrieval.
//! The only interface to Metal or storage is a safe core port.
#![forbid(unsafe_code)]
mod parity;
mod sampler;
mod schedule;
pub use major_metal_format::{
    Directory, Error as FormatError, Fv51, Gguf, Tensor, is_fv51, is_fv51_server, parse_fv51,
    parse_gguf, parse_named,
};
pub use parity::*;
pub use sampler::*;
pub use schedule::*;

use major_metal_core::{
    BudgetError, CoreError,
    ports::{BackendError, StoreError},
};
/// Runtime failures preserve adapter types and never carry prompt content.
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    InvalidConfig,
    Context,
    Limit,
    NonFinite,
    Reference,
    Cancelled,
    Busy,
    Missing,
    Provenance,
    Corrupt,
    Backend(BackendError),
    Store(StoreError),
    Core(CoreError),
    Budget(BudgetError),
    Format(major_metal_format::Error),
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "runtime: {self:?}")
    }
}
impl std::error::Error for Error {}
macro_rules! convert{
 ($($ty:ty=>$v:ident),*)=>{$(
 impl From<$ty> for Error{fn from(err:$ty)->Self{Self::$v(err)}}
 )*}
}
convert!(BackendError=>Backend,StoreError=>Store,CoreError=>Core,BudgetError=>Budget,
 major_metal_format::Error=>Format);
impl From<std::num::TryFromIntError> for Error {
    fn from(_: std::num::TryFromIntError) -> Self {
        Self::Limit
    }
}
type Result<T> = std::result::Result<T, Error>;
mod batching;
mod compute;
mod trellis_ops;
pub use compute::*;
mod cards;
mod emeans;
mod engine;
mod fv51_ops;
mod prefill;
mod sparse;
pub use sparse::*;
mod kv_cache;
mod shared_prefix;
pub use major_metal_format::ikv;
pub use shared_prefix::*;
mod q4k_ops;
pub use kv_cache::*;
mod lanes;
pub use lanes::*;
mod cartridge_pool;
pub use cartridge_pool::*;
mod paged_slab;
pub use paged_slab::*;
mod router_v2;
pub use major_metal_format::irx;
pub use router_v2::*;
