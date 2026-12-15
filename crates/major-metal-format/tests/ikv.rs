#![forbid(unsafe_code)]
use major_metal_core::{limits::*, *};
use major_metal_format::ikv::*;
use std::io::Cursor;
const MODEL: [u8; 32] = [9; 32];
#[test]
fn incremental_ikv() {
    for mode in [KvMode::Fp16, KvMode::Kv8, KvMode::WhtKv4] {
        let file = Ikv::new(mode, Tokens(17), Tokens(2), 8, "α", MODEL).unwrap();
        let mut out = Cursor::new(Vec::new());
        file.write(&mut out, |part, _, slice| {
            slice.fill(if part == Section::Tokens { 0 } else { 3 });
            Ok(())
        })
        .unwrap();
        let mut data = out.into_inner();
        let digest = digest(&data);
        let size = Bytes(data.len() as u64);
        assert_eq!(size, file.file_size());
        assert_eq!(HEADER_SIZE as u64, IKV_HEADER_BYTES);
        assert!(Ikv::verify(&data, &[1; 32]).is_err());
        assert_eq!(Ikv::verify(&data, &MODEL).unwrap().header().label, "α");
        let (verified, computed_digest) = Ikv::verify_with_digest(&data, &MODEL).unwrap();
        assert_eq!(verified.header().label, "α");
        assert_eq!(computed_digest, digest);
        let mut no_hash = IkvVerifier::start_without_digest(&data, size, &MODEL).unwrap();
        no_hash.update(&data[HEADER_SIZE..]).unwrap();
        assert!(no_hash.finish(Some(digest)).is_err());
        let start = || IkvVerifier::start(&data, size, &MODEL).unwrap();
        assert!(start().finish(Some(digest)).is_err());
        let mut good = start();
        for chunk in data[HEADER_SIZE..].chunks(4093) {
            good.update(chunk).unwrap()
        }
        assert_eq!(good.finish(Some(digest)).unwrap().header().label, "α");
        let mut bad = start();
        bad.update(&data[HEADER_SIZE..]).unwrap();
        assert!(bad.finish(Some([0; 32])).is_err());
        data[HEADER_SIZE + 9] ^= 1;
        assert!(Ikv::verify(&data, &MODEL).is_err());
        data[HEADER_SIZE + 9] ^= 1;
        let end = data.len();
        data[end - 4..].copy_from_slice(&VOCAB.to_le_bytes());
        assert!(Ikv::verify(&data, &MODEL).is_err());
        for pos in [0, 8, 24, 32, 40, 44, 56, 64, 72, 80, 344] {
            data[pos] ^= 127;
            assert!(Ikv::parse_header(&data, size).is_err());
            data[pos] ^= 127;
        }
        assert!(Ikv::parse_header(&data, Bytes(size.0 - 1)).is_err());
    }
}
#[test]
fn geometry() {
    let build = |n, swa, bos, label: &str| {
        Ikv::new(KvMode::WhtKv4, Tokens(n), Tokens(swa), bos, label, MODEL)
    };
    assert!(build(1, 0, 0, "a").is_ok());
    assert!(build(0, 0, 0, "a").is_err());
    assert!(build(1, 2, 0, "a").is_err());
    assert!(build(1025, 1025, 0, "a").is_err());
    assert!(build(1, 0, 65, "a").is_err());
    assert!(build(1, 0, 64, &"a".repeat(256)).is_ok());
    assert!(build(1, 0, 64, &"a".repeat(257)).is_err());
    assert!(build(1, 0, 64, " ").is_err());
    assert!(build(u64::MAX, 0, 0, "a").is_err());
}
proptest::proptest! {
 #[test]
 fn hostile_header(bytes in proptest::collection::vec(proptest::prelude::any::<u8>(),0..4097)){
    let _=Ikv::parse_header(&bytes,Bytes(u64::MAX));
 }
}
