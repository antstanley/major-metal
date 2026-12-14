//! Apple Silicon implementations of the core compute, filesystem and OS ports.
#![deny(unsafe_code)]
#[allow(unsafe_code)]
mod buffer;
#[allow(unsafe_code)]
mod cartridge_store;
mod compiler;
mod device;
#[allow(unsafe_code)]
mod dispatch;
#[allow(unsafe_code)]
mod mmap;
#[allow(unsafe_code)]
mod pressure;
#[allow(unsafe_code)]
mod sysctl;
pub use cartridge_store::{ApfsStore, spill_file};
pub use device::Metal;
use major_metal_core::ports::BackendError;
pub use mmap::open_mmap;
use objc2::{rc::Retained, runtime::ProtocolObject};
pub use pressure::Pressure;
pub use sysctl::MemoryProbe;
type Object<T> = Retained<ProtocolObject<T>>;
type Result<T> = std::result::Result<T, BackendError>;
