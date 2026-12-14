//! Immutable backing is essential. A read-only FD alone cannot prevent another writer
//! from truncating the inode while Metal has an outstanding GPU address.
use major_metal_core::{
    Bytes,
    ports::{BackendError, MappedFile},
};
use memmap2::Mmap;
use std::{
    fs::File,
    os::unix::{fs::MetadataExt, io::AsRawFd},
    path::Path,
    sync::Arc,
};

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

fn snapshot(path: &Path) -> std::io::Result<File> {
    let source = File::open(path)?;
    if !source.metadata()?.is_file() {
        return Err(std::io::ErrorKind::InvalidInput.into());
    }
    let parent = path
        .parent()
        .filter(|s| !s.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    // A private directory on the same volume keeps clonefile atomic and copy-on-write.
    let temp = tempfile::Builder::new()
        .permissions(std::os::unix::fs::PermissionsExt::from_mode(0o700))
        .tempdir_in(parent)?;
    let dir = File::open(temp.path())?;
    // SAFETY: Both FDs remain open, the relative name is a single static C string,
    // and no mutable or borrowed mapping of the new inode exists yet.
    let rc =
        unsafe { libc::fclonefileat(source.as_raw_fd(), dir.as_raw_fd(), c"view".as_ptr(), 0) };
    if rc != 0 {
        return Err(std::io::Error::last_os_error());
    }
    let view = temp.path().join("view");
    let file = File::open(&view)?;
    std::fs::remove_file(view)?;
    let meta = file.metadata()?;
    if meta.nlink() != 0 || !meta.is_file() || meta.len() == 0 {
        return Err(std::io::ErrorKind::InvalidData.into());
    }
    assert_eq!(meta.nlink(), 0);
    assert!(meta.len() > 0);
    Ok(file)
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
