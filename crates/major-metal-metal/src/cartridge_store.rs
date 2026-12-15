use major_metal_core::{
    Bytes,
    ports::{CartridgeReader, CartridgeStore, SpillFile, StoreError},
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
        uncached(&file)?;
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
        if out.is_empty() {
            return self.verify();
        }
        self.verify()?;
        assert_eq!(out.len(), range.len());
        assert!(range.end as u64 <= self.original.len());
        self.file
            .read_exact_at(out, offset.0)
            .map_err(|_| StoreError::Io)?;
        self.verify()
    }
}

fn uncached(file: &File) -> Result<(), StoreError> {
    // SAFETY: Darwin accepts one int for F_NOCACHE. The borrowed descriptor
    // remains open for the syscall, and no pointer is passed or stored.
    if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) } != 0 {
        return Err(StoreError::Io);
    }
    Ok(())
}
struct Spill {
    file: File,
    end: Bytes,
}
/// The anonymous file is released by the OS even if the process terminates.
pub fn spill_file() -> Result<Box<dyn SpillFile>, StoreError> {
    let file = tempfile::tempfile().map_err(|_| StoreError::Io)?;
    uncached(&file)?;
    Ok(Box::new(Spill {
        file,
        end: Bytes(0),
    }))
}
impl CartridgeReader for Spill {
    fn len_bytes(&self) -> Bytes {
        self.end
    }
    fn read_slice_uncached(&self, offset: Bytes, out: &mut [u8]) -> Result<(), StoreError> {
        let count = Bytes(out.len() as u64);
        offset
            .range(count, self.end)
            .map_err(|_| StoreError::Bounds)?;
        assert!(offset <= self.end);
        assert!(count <= self.end);
        self.file
            .read_exact_at(out, offset.0)
            .map_err(|_| StoreError::Io)
    }
}
impl SpillFile for Spill {
    fn append(&mut self, offset: Bytes, page: &[u8]) -> Result<(), StoreError> {
        if self.end != offset || page.is_empty() {
            return Err(StoreError::Bounds);
        }
        let next = offset
            .0
            .checked_add(page.len() as u64)
            .ok_or(StoreError::Bounds)?;
        if next > i64::MAX as u64 {
            return Err(StoreError::Bounds);
        }
        self.file
            .write_all_at(page, offset.0)
            .map_err(|_| StoreError::Io)?;
        assert!(next > self.end.0);
        assert!(self.file.as_raw_fd() >= 0);
        self.end = Bytes(next);
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    #[test]
    fn uncached_append_only() {
        let mut file = spill_file().unwrap();
        let page = vec![7; 16384];
        file.append(Bytes(0), &page).unwrap();
        assert_eq!(file.append(Bytes(0), &page), Err(StoreError::Bounds));
        let mut buf = [0; 32];
        assert!(
            file.read_slice_uncached(file.len_bytes(), &mut buf)
                .is_err()
        );
        file.read_slice_uncached(Bytes(8), &mut buf).unwrap();
        assert_eq!(buf, [7; 32]);
    }

    #[test]
    fn empty_slice_read_verifies_and_detects_replacement() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("chunk");
        std::fs::write(&path, b"abcd").unwrap();
        let store = ApfsStore(dir.path().into());
        let reader = store.open("chunk").unwrap();
        assert_eq!(reader.read_slice_uncached(Bytes(0), &mut []), Ok(()));
        assert_eq!(reader.read_slice_uncached(Bytes(4), &mut []), Ok(()));
        assert_eq!(
            reader.read_slice_uncached(Bytes(5), &mut []),
            Err(StoreError::Bounds)
        );
        // Replacing the underlying file must still invalidate zero-length reads.
        std::fs::write(&path, b"wxyz!").unwrap();
        assert_eq!(
            reader.read_slice_uncached(Bytes(0), &mut []),
            Err(StoreError::Changed)
        );
    }
}
