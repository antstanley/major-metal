#![forbid(unsafe_code)]
use major_metal_core::{
    Bytes,
    ports::{CartridgeStore, StoreError},
};
use major_metal_metal::{ApfsStore, open_mmap};

#[test]
fn replacement_preserves_mapping_and_invalidates_reader() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chunk");
    std::fs::write(&path, b"abc").unwrap();
    let store = ApfsStore(dir.path().into());
    assert!(store.open("../chunk").is_err());
    let view = open_mmap(&path).unwrap();
    let reader = store.open("chunk").unwrap();
    assert_eq!(view.len_bytes(), Bytes(3));
    assert_eq!(
        view.as_slice().as_ptr().addr() % view.page_size_bytes() as usize,
        0
    );
    let mut buf = [0; 2];
    reader.read_slice_uncached(Bytes(1), &mut buf).unwrap();
    assert_eq!(&buf, b"bc");
    assert_eq!(
        reader.read_slice_uncached(Bytes(2), &mut buf),
        Err(StoreError::Bounds)
    );
    std::fs::write(&path, b"").unwrap();
    assert_eq!(view.as_slice(), b"abc");
    assert_eq!(
        reader.read_slice_uncached(Bytes(0), &mut buf),
        Err(StoreError::Changed)
    );
    assert!(open_mmap(&path).is_err());
}
#[test]
#[ignore = "requires MAJOR_METAL_MODEL on a writable APFS volume"]
fn published_gguf() {
    let file = open_mmap(std::env::var("MAJOR_METAL_MODEL").unwrap()).unwrap();
    let gguf = major_metal_format::parse_gguf(file.as_slice()).unwrap();
    assert_eq!(gguf.tokenizer.tokens.len(), 200058);
    assert_eq!(gguf.manifest.file_size_bytes, file.len_bytes());
    assert_eq!(gguf.manifest.trellis_tensors.len(), 201);
}
