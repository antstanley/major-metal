use crate::{Error, Result};
use major_metal_core::{Bytes, limits::GGUF_STRING_BYTES_MAX};
pub(crate) struct Cursor<'a> {
    pub data: &'a [u8],
    pub at: u64,
}
impl<'a> Cursor<'a> {
    pub fn take(&mut self, len: u64) -> Result<&'a [u8]> {
        let range = Bytes(self.at)
            .range(Bytes(len), Bytes(u64::try_from(self.data.len())?))
            .map_err(|_| Error::Truncated)?;
        let value = self.data.get(range).ok_or(Error::Truncated)?;
        self.at = self.at.checked_add(len).ok_or(Error::Overflow)?;
        assert!(self.at >= len);
        assert_eq!(value.len(), usize::try_from(len)?);
        Ok(value)
    }
    pub fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        let start = self.at;
        let data = self.take(u64::try_from(N)?)?;
        assert_eq!(N, data.len());
        assert_eq!(self.at - start, u64::try_from(N)?);
        data.try_into().map_err(|_| Error::Truncated)
    }
    pub fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    pub fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }
    pub fn string(&mut self) -> Result<&'a str> {
        let len = self.u64()?;
        if len > GGUF_STRING_BYTES_MAX {
            return Err(Error::Limit);
        }
        let data = self.take(len)?;
        assert!(len <= GGUF_STRING_BYTES_MAX);
        assert!(self.at >= len);
        str::from_utf8(data).map_err(|_| Error::Encoding)
    }
}
pub(crate) fn align(offset: u64, alignment: u64) -> Result<u64> {
    // Metal buffer bindings require at least 16-byte alignment for tensor data.
    if alignment < 16 || !alignment.is_multiple_of(16) {
        return Err(Error::Alignment);
    }
    let n = offset
        .checked_next_multiple_of(alignment)
        .ok_or(Error::Overflow)?;
    assert!(n >= offset);
    assert!(n.is_multiple_of(alignment));
    Ok(n)
}
