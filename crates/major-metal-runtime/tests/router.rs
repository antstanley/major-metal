#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used)]
use major_metal_runtime::{irx::*, *};
fn build() -> Vec<u8> {
    let labels = ["hub", "north", "south"];
    let chunks = labels
        .iter()
        .map(|s| Chunk {
            label: s.to_string(),
            file: format!("{s}.ikv"),
            digest: ikv::digest(s.as_bytes()),
        })
        .collect();
    let notes = labels
        .iter()
        .enumerate()
        .map(|(i, s)| Note {
            filename: format!("{s}.md"),
            chunk: u32::try_from(i).unwrap(),
        })
        .collect();
    let mut b = IndexBuilder::new(chunks, notes).unwrap();
    b.add(0, "- [Quasar](north.md)\n- [Pulsar](south.md)")
        .unwrap();
    b.add(1, &format!("{} deepSea salt", " ".repeat(8400)))
        .unwrap();
    b.add(2, "cloudForest trail").unwrap();
    b.finish("Demo").unwrap()
}
#[test]
fn routes() {
    let data = build();
    assert_eq!(data, build());
    let r = Router::load(&data).unwrap();
    let plan = r.route("north.md? Cite the sources.", 2, None).unwrap();
    assert_eq!(plan.tier, RouteTier::Tier0Filename);
    assert_eq!(plan.stripped_suffixes, ["Cite the sources."]);
    let d = r.route("deep sea", 2, None).unwrap();
    assert_eq!(d.selected_chunks, ["north"]);
    let d = r.route("Quasar", 2, None).unwrap();
    assert_eq!(d.selected_chunks, ["north"]);
    let d = r
        .route("deepSea cloud forest? Do not modify files.", 2, Some("hub"))
        .unwrap();
    assert_eq!(d.tier, RouteTier::Tier2Complementary);
    assert!(d.selected_chunks.contains(&"north".to_string()));
    assert!(d.selected_chunks.contains(&"south".to_string()));
    let d = r
        .route("\"Question? Cite the documents.\"", 2, None)
        .unwrap();
    assert!(d.stripped_suffixes.is_empty());
    assert!(r.route("a", 0, None).is_err());
    assert!(r.route("a", 13, None).is_err());
    assert!(r.route("a", 1, Some("missing")).is_err());
    let query = (0..129).map(|n| format!("term{n} ")).collect::<String>();
    assert!(r.route(&query, 1, None).is_err());
}
#[test]
fn filename_route_enforces_the_same_term_limit() {
    let router = Router::load(&build()).unwrap();
    for count in 127..=129 {
        let mut query = String::from("north.md");
        for n in 2..count {
            query.push_str(&format!(" term{n}"));
        }
        let result = router.route(&query, 1, None);
        if count <= 128 {
            assert_eq!(result.unwrap().tier, RouteTier::Tier0Filename);
        } else {
            assert!(matches!(result, Err(Error::Limit)));
        }
    }
}
#[test]
fn irx_integrity() {
    let mut data = build();
    for i in [0, 8, 12, 20, 28, 40, 44, 52, 84, data.len() - 1] {
        data[i] ^= 127;
        assert!(Router::load(&data).is_err());
        data[i] ^= 127;
    }
    for end in [0, 7, 51, 83, data.len() - 1] {
        assert!(Router::load(&data[..end]).is_err())
    }
    let mut t = RouterIndex::load(&data).unwrap().tables;
    t.chunks[1].digest = [0; 32];
    assert!(t.encode("x").is_err());
    t.chunks[1].digest = [1; 32];
    t.regions[0].note = u32::MAX;
    assert!(t.encode("x").is_err());
}
#[test]
fn duplicate_subterms_and_subterm_cap() {
    let labels = ["alpha", "beta"];
    let chunks: Vec<_> = labels
        .iter()
        .map(|s| Chunk {
            label: s.to_string(),
            file: format!("{s}.ikv"),
            digest: ikv::digest(s.as_bytes()),
        })
        .collect();
    let notes: Vec<_> = labels
        .iter()
        .enumerate()
        .map(|(i, s)| Note {
            filename: format!("{s}.md"),
            chunk: u32::try_from(i).unwrap(),
        })
        .collect();
    let mut b = IndexBuilder::new(chunks, notes).unwrap();
    b.add(0, "foo bar").unwrap();
    b.add(1, "baz targetword").unwrap();
    let r = Router::load(&b.finish("subterms").unwrap()).unwrap();

    // "fooBarFoo" must not double-count "foo" postings or IDF relative to "fooBar".
    let once = r.route("fooBar", 1, None).unwrap();
    let dup = r.route("fooBarFoo", 1, None).unwrap();
    assert_eq!(once.selected_chunks, ["alpha"]);
    assert_eq!(dup.selected_chunks, ["alpha"]);
    assert_eq!(dup.postings_examined, once.postings_examined);
    assert!((dup.primary_idf_coverage - once.primary_idf_coverage).abs() < 1e-12);

    // Alternating alphanumeric words exceeding the sub-term cap must not hit a false Error::Limit.
    let mut heavy = String::new();
    for w in 0..64 {
        for n in 0..16 {
            heavy.push_str(&format!("x{w}y{n}"));
        }
        heavy.push(' ');
    }
    heavy.push_str("targetword");
    let capped = r.route(&heavy, 1, None).unwrap();
    assert_eq!(capped.selected_chunks, ["beta"]);
}
#[test]
fn out_of_bounds_note_does_not_corrupt_builder() {
    let make = || {
        let chunks = vec![Chunk {
            label: "c0".into(),
            file: "c0.ikv".into(),
            digest: ikv::digest(b"c0"),
        }];
        let notes = vec![
            Note {
                filename: "a.md".into(),
                chunk: 0,
            },
            Note {
                filename: "b.md".into(),
                chunk: 0,
            },
        ];
        IndexBuilder::new(chunks, notes).unwrap()
    };
    // Out-of-bounds note must not satisfy finish() when a real note is missing.
    let mut b1 = make();
    assert_eq!(b1.add(99, "invalid"), Err(Error::InvalidConfig));
    b1.add(0, "valid zero").unwrap();
    assert_eq!(b1.finish("demo"), Err(Error::Missing));

    // Adding all valid notes after a rejected out-of-bounds call must succeed without panicking.
    let mut b2 = make();
    assert_eq!(b2.add(99, "invalid"), Err(Error::InvalidConfig));
    b2.add(0, "valid zero").unwrap();
    b2.add(1, "valid one").unwrap();
    assert!(b2.finish("demo").is_ok());

    // Failing mid-note inside region() (UTF-8 word > STRING_BYTES_MAX bytes within one passage)
    // must NOT mark the note as added.
    let mut b3 = make();
    let oversized = "é".repeat(STRING_BYTES_MAX / 2 + 1);
    assert_eq!(b3.add(0, &format!("prefix {oversized}")), Err(Error::Limit));
    b3.add(1, "valid one").unwrap();
    assert_eq!(b3.finish("demo"), Err(Error::Missing));
}
