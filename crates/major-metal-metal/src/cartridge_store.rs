use major_metal_core::{
    Bytes,
    ports::{CartridgeReader, CartridgeStore, StoreError},
};
use std::fs::{File, Metadata, OpenOptions};
use std::os::unix::{
    fs::{FileExt, MetadataExt, OpenOptionsExt},
    io::AsRawFd,
};
use std::path::PathBuf;

/// Directory-scoped cartridge storage. Only single-component filenames are valid.
pub struct ApfsStore(pub PathBuf);

struct Reader {
    file: File,
    path: PathBuf,
    original: Metadata,
}
impl CartridgeStore for ApfsStore {
    fn open(&self, name: &str) -> Result<Box<dyn CartridgeReader>, StoreError> {
        if name.trim().is_empty()
            || name.contains('/')
            || matches!(name, "." | "..")
            || name.contains('\0')
        {
            return Err(StoreError::InvalidName);
        }
        let path = self.0.join(name);
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(&path)
            .map_err(|_| StoreError::Io)?;
        let original = file.metadata().map_err(|_| StoreError::Io)?;
        if !original.is_file() {
            return Err(StoreError::InvalidName);
        }
        assert!(original.is_file());
        assert!(file.as_raw_fd() >= 0);
        // SAFETY: This Darwin fcntl command accepts one int argument. The FD remains
        // open in Reader, and no pointer is passed or stored.
        if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) } != 0 {
            return Err(StoreError::Io);
        }
        Ok(Box::new(Reader {
            file,
            path,
            original,
        }))
    }
}
impl Reader {
    fn verify(&self) -> Result<(), StoreError> {
        let m = self
            .path
            .symlink_metadata()
            .map_err(|_| StoreError::Changed)?;
        let old = &self.original;
        if m.dev() != old.dev()
            || m.ino() != old.ino()
            || m.len() != old.len()
            || m.ctime() != old.ctime()
            || m.ctime_nsec() != old.ctime_nsec()
            || m.mtime() != old.mtime()
            || m.mtime_nsec() != old.mtime_nsec()
        {
            return Err(StoreError::Changed);
        }
        assert_eq!(old.dev(), m.dev());
        assert_eq!(old.ino(), m.ino());
        Ok(())
    }
}
impl CartridgeReader for Reader {
    fn len_bytes(&self) -> Bytes {
        Bytes(self.original.len())
    }
    fn read_slice_uncached(&self, offset: Bytes, out: &mut [u8]) -> Result<(), StoreError> {
        let range = offset
            .range(Bytes(out.len() as u64), self.len_bytes())
            .map_err(|_| StoreError::Bounds)?;
        self.verify()?;
        assert_eq!(out.len(), range.len());
        assert!(range.end as u64 <= self.original.len());
        self.file
            .read_exact_at(out, offset.0)
            .map_err(|_| StoreError::Io)?;
        self.verify()
    }
}
