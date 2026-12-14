//! Domain values, resource limits and ports. No GPU or serialization dependencies.
#![forbid(unsafe_code)]
mod ids;
pub mod limits;
mod memory_budget;
mod model;
pub mod ports;
mod session;
pub use ids::*;
pub use memory_budget::*;
pub use model::*;
pub use session::*;

macro_rules! unit {
    ($name:ident, $repr:ty) => {
        #[doc = concat!("A quantity in ",stringify!($name), ".")]
        #[derive(Default, Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(pub $repr);
    };
}
unit!(Bytes, u64);
unit!(Tokens, u64);
unit!(Pages, u32);
unit!(LayerSlot, u8);
unit!(LaneId, u8);
/// Duration measured by the backend, including fractional milliseconds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Milliseconds(pub f64);

impl Bytes {
    /// Returns a host range only if the complete span lies within the logical allocation.
    pub fn range(self, length: Bytes, limit: Bytes) -> Result<std::ops::Range<usize>, CoreError> {
        let end = self.0.checked_add(length.0).ok_or(CoreError::Bounds)?;
        if end > limit.0 {
            return Err(CoreError::Bounds);
        }
        assert!(self.0 <= end);
        assert_eq!(end - self.0, length.0);
        Ok(usize::try_from(self.0).map_err(|_| CoreError::Bounds)?
            ..usize::try_from(end).map_err(|_| CoreError::Bounds)?)
    }
}

/// Failures safe to propagate across a domain port.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoreError {
    Bounds,
    InvalidDevice,
    Pressure,
    InvalidSession,
    InvalidTime,
    InvalidChat,
    InvalidConfig,
    InvalidModel,
    Context,
    Clock,
}
impl std::fmt::Display for CoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for CoreError {}
pub mod abi;
