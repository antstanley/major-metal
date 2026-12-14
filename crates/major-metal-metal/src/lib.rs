//! Apple Silicon implementations of the core compute, filesystem and OS ports.
#![deny(unsafe_code)]
#[allow(unsafe_code)]
mod cartridge_store;
#[allow(unsafe_code)]
mod mmap;
pub use cartridge_store::ApfsStore;
pub use mmap::open_mmap;
