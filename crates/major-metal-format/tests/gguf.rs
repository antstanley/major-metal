#![forbid(unsafe_code)]
use major_metal_core::{TrellisKind, limits::*};
use major_metal_format::{Error, TrellisTile, parse_gguf, row_bytes};
use proptest::prelude::*;
#[test]
fn rejects_invalid_headers() {
    assert_eq!(parse_gguf(b"FUGG").err(), Some(Error::Magic));
    assert_eq!(parse_gguf(b"GGUF\0\0\0\x03").err(), Some(Error::Version));
    let mut file = b"GGUF\x03\0\0\0".to_vec();
    file.extend_from_slice(&(u64::from(GGUF_TENSORS_MAX) + 1).to_le_bytes());
    assert_eq!(parse_gguf(&file).err(), Some(Error::Limit));
}
#[test]
fn rates() {
    for (tag, bits, valid) in [
        (0, 0, false),
        (0, 1, true),
        (0, 4, true),
        (0, 5, false),
        (3, 10, true),
        (3, 11, false),
        (2, 0, true),
        (2, 4, false),
        (1, 2, false),
    ] {
        let mut desc = [0; 32];
        desc[0] = tag;
        desc[4] = bits;
        assert_eq!(TrellisTile::parse(&desc).is_ok(), valid);
        if tag == 2 && valid {
            assert_eq!(TrellisTile::parse(&desc).unwrap().kind, TrellisKind::Nvfp4);
        }
    }
}
#[test]
fn quant_blocks() {
    for (tag, width, n) in [(6, 32, 22), (8, 32, 34), (12, 256, 144), (14, 256, 210)] {
        assert_eq!(row_bytes(tag, width), Ok(n));
        assert_eq!(row_bytes(tag, width - 1), Err(Error::Shape));
        assert_eq!(row_bytes(tag, width + 1), Err(Error::Shape));
    }
    assert_eq!(row_bytes(0, u64::MAX), Err(Error::Overflow));
    assert_eq!(row_bytes(99, 64), Err(Error::Type));
}
proptest! {
 #[test]
 fn corrupt_metadata_never_panics(payload in proptest::collection::vec(any::<u8>(),0..4096)){
   let mut bytes=b"GGUF\x03\0\0\0".to_vec();
   bytes.extend_from_slice(&1u64.to_le_bytes());bytes.extend_from_slice(&1u64.to_le_bytes());
   bytes.extend_from_slice(&payload);
   prop_assert!(parse_gguf(&bytes).is_err());
 }
}
