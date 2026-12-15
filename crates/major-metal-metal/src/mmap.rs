//! Immutable backing is essential. A read-only FD alone cannot prevent another writer
//! from truncating the inode while Metal has an outstanding GPU address.
use major_metal_core::{
    Bytes,
    ports::{BackendError, MappedFile},
};
use memmap2::Mmap;
use std::{
    ffi::OsStr,
    fs::{File, OpenOptions},
    io::ErrorKind,
    os::unix::{
        ffi::OsStrExt,
        fs::{MetadataExt, OpenOptionsExt, PermissionsExt},
        io::{AsRawFd, FromRawFd},
    },
    path::{Path, PathBuf},
    sync::Arc,
};

/// Darwin `<sys/clonefile.h>` flag that avoids copying foreign ownership to the private clone.
const CLONE_NOOWNERCOPY: u32 = 0x0002;
/// Fixed buffer size required by Darwin `fcntl(F_GETPATH)`.
const DARWIN_PATH_MAX_BYTES: usize = libc::PATH_MAX as usize;
/// Required private directory permission mask for clone staging directories.
const PRIVATE_DIR_MODE: u32 = 0o700;

pub(crate) struct Mapping {
    pub(crate) data: Mmap,
    page: u32,
}
impl MappedFile for Mapping {
    fn len_bytes(&self) -> Bytes {
        Bytes(self.data.len() as u64)
    }
    fn as_slice(&self) -> &[u8] {
        &self.data
    }
    fn page_size_bytes(&self) -> u32 {
        self.page
    }
}
pub(crate) fn page_size() -> Result<u32, BackendError> {
    // SAFETY: sysconf takes a constant selector and has no pointer arguments.
    let result = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    match result {
        4096 => Ok(4096),
        16384 => Ok(16384),
        _ => Err(BackendError::Mapping),
    }
}

fn resolve_parent(source: &File, path: &Path) -> PathBuf {
    let mut buf = [0u8; DARWIN_PATH_MAX_BYTES];
    assert!(source.as_raw_fd() >= 0);
    assert_eq!(buf.len(), DARWIN_PATH_MAX_BYTES);
    // SAFETY: `source` is an open descriptor and `buf` provides the full PATH_MAX
    // bytes mandated by Darwin `F_GETPATH`, which writes a NUL-terminated path.
    let rc = unsafe { libc::fcntl(source.as_raw_fd(), libc::F_GETPATH, buf.as_mut_ptr()) };
    if rc == 0
        && let Some(nul) = buf.iter().position(|&b| b == 0)
        && nul > 0
        && let Some(parent) = Path::new(OsStr::from_bytes(&buf[..nul])).parent()
        && !parent.as_os_str().is_empty()
    {
        return parent.to_path_buf();
    }
    if let Ok(canon) = std::fs::canonicalize(path)
        && let Some(parent) = canon.parent()
        && !parent.as_os_str().is_empty()
    {
        return parent.to_path_buf();
    }
    path.parent()
        .filter(|s| !s.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
        .to_path_buf()
}

fn create_private_tempdir(parent: &Path) -> std::io::Result<tempfile::TempDir> {
    let builder = || {
        let mut b = tempfile::Builder::new();
        b.permissions(PermissionsExt::from_mode(PRIVATE_DIR_MODE));
        b
    };
    match builder().tempdir_in(parent) {
        Ok(temp) => Ok(temp),
        Err(err)
            if matches!(
                err.kind(),
                ErrorKind::PermissionDenied | ErrorKind::ReadOnlyFilesystem
            ) || matches!(
                err.raw_os_error(),
                Some(libc::EROFS | libc::EACCES | libc::EPERM)
            ) =>
        {
            // Fall back to the process temp directory when the model resides in a
            // read-only directory on the same APFS volume.
            builder().tempdir_in(std::env::temp_dir())
        }
        Err(err) => Err(err),
    }
}

fn open_verified_dir(path: &Path, euid: u32) -> std::io::Result<File> {
    let dir = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)?;
    let meta = dir.metadata()?;
    if !meta.is_dir() || meta.uid() != euid || (meta.mode() & 0o777) != PRIVATE_DIR_MODE {
        return Err(ErrorKind::PermissionDenied.into());
    }
    assert_eq!(meta.uid(), euid);
    assert_eq!(meta.mode() & 0o777, PRIVATE_DIR_MODE);
    Ok(dir)
}

fn clone_and_unlink(source: &File, dir: &File, euid: u32) -> std::io::Result<File> {
    assert!(source.as_raw_fd() >= 0);
    assert!(dir.as_raw_fd() >= 0);
    // SAFETY: Both FDs remain open, the relative name is a single static C string,
    // and no mutable or borrowed mapping of the new inode exists yet.
    let rc = unsafe {
        libc::fclonefileat(
            source.as_raw_fd(),
            dir.as_raw_fd(),
            c"view".as_ptr(),
            CLONE_NOOWNERCOPY,
        )
    };
    if rc != 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `dir` is an open verified directory FD and `"view"` is a NUL-terminated
    // single path component; `O_NOFOLLOW | O_CLOEXEC` prevents symlink traversal and FD leaks.
    let fd = unsafe {
        libc::openat(
            dir.as_raw_fd(),
            c"view".as_ptr(),
            libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if fd < 0 {
        let err = std::io::Error::last_os_error();
        // SAFETY: `dir` is open and `"view"` is a valid static C string; best-effort cleanup.
        unsafe {
            libc::unlinkat(dir.as_raw_fd(), c"view".as_ptr(), 0);
        }
        return Err(err);
    }
    // SAFETY: `openat` returned a fresh owned file descriptor >= 0.
    let file = unsafe { File::from_raw_fd(fd) };
    // SAFETY: `dir` is open and `"view"` is a single static C string.
    let unlink_rc = unsafe { libc::unlinkat(dir.as_raw_fd(), c"view".as_ptr(), 0) };
    if unlink_rc != 0 {
        return Err(std::io::Error::last_os_error());
    }
    let meta = file.metadata()?;
    if meta.nlink() != 0 || !meta.is_file() || meta.len() == 0 || meta.uid() != euid {
        return Err(ErrorKind::InvalidData.into());
    }
    assert_eq!(meta.nlink(), 0);
    assert!(meta.len() > 0);
    assert_eq!(meta.uid(), euid);
    Ok(file)
}

fn snapshot(path: &Path) -> std::io::Result<File> {
    let source = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK | libc::O_CLOEXEC)
        .open(path)?;
    if !source.metadata()?.is_file() {
        return Err(ErrorKind::InvalidInput.into());
    }
    // SAFETY: `geteuid` takes no arguments and cannot fail.
    let euid = unsafe { libc::geteuid() };
    let real_parent = resolve_parent(&source, path);
    // A private directory on the same volume keeps clonefile atomic and copy-on-write.
    let temp = create_private_tempdir(&real_parent)?;
    let dir = open_verified_dir(temp.path(), euid)?;
    clone_and_unlink(&source, &dir, euid)
}

/// Open an APFS clone in a private sibling directory and immediately unlink it.
/// Non-clonable or empty files return Mapping. No writable mapping escapes.
pub fn open_mmap(path: impl AsRef<Path>) -> Result<Arc<dyn MappedFile>, BackendError> {
    let file = snapshot(path.as_ref()).map_err(|_| BackendError::Mapping)?;
    let page = page_size()?;
    let len = file.metadata().map_err(|_| BackendError::Mapping)?.len();
    let size = usize::try_from(len).map_err(|_| BackendError::Bounds)?;
    if size == 0 || size > isize::MAX as usize {
        return Err(BackendError::Bounds);
    }
    assert!(len > 0);
    assert!(size <= isize::MAX as usize);
    // SAFETY: The sole file handle is read-only, points to an unlinked, private
    // APFS clone, and spans the entire checked region. mmap retains the inode.
    let data = unsafe { Mmap::map(&file) }.map_err(|_| BackendError::Mapping)?;
    if data.len() != size || !data.as_ptr().addr().is_multiple_of(page as usize) {
        return Err(BackendError::Mapping);
    }
    Ok(Arc::new(Mapping { data, page }))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use std::ffi::CString;

    struct ModeGuard<'a>(&'a Path);
    impl Drop for ModeGuard<'_> {
        fn drop(&mut self) {
            // Restore directory writability so TempDir cleanup always succeeds.
            let _ = std::fs::set_permissions(self.0, PermissionsExt::from_mode(0o755));
        }
    }

    #[test]
    fn open_mmap_rejects_fifo_without_blocking() {
        let dir = tempfile::tempdir().unwrap();
        let fifo = dir.path().join("pipe");
        let c_path = CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: `c_path` is a valid NUL-terminated path inside our private tempdir.
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
        assert_eq!(open_mmap(&fifo).err(), Some(BackendError::Mapping));
    }

    #[test]
    fn open_mmap_succeeds_from_read_only_parent_dir() {
        let dir = tempfile::tempdir().unwrap();
        let ro_dir = dir.path().join("readonly");
        std::fs::create_dir(&ro_dir).unwrap();
        let file_path = ro_dir.join("weights.bin");
        std::fs::write(&file_path, b"readonly-model-bytes").unwrap();
        std::fs::set_permissions(&ro_dir, PermissionsExt::from_mode(0o555)).unwrap();
        let _restore = ModeGuard(&ro_dir);

        let mapped = open_mmap(&file_path).unwrap();
        assert_eq!(mapped.as_slice(), b"readonly-model-bytes");
    }
}
