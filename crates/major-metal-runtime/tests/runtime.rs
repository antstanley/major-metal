#![forbid(unsafe_code)]
use major_metal_core::{IdSource, Tokens, limits::*};
use major_metal_runtime::*;
struct Fixed;
impl IdSource for Fixed {
    fn unix_ms(&self) -> u64 {
        0
    }
    fn entropy(&self) -> u64 {
        42
    }
}
#[test]
fn full_schedule_and_reuse() {
    let steps = schedule();
    let global: Vec<_> = steps.iter().filter(|l| l.global).map(|l| l.slot).collect();
    assert_eq!(
        global.iter().map(|s| s.0).collect::<Vec<_>>(),
        [0, 1, 2, 4, 5, 6, 7, 3]
    );
    for mode in [
        SparseLeaderMode::Full8,
        SparseLeaderMode::Basin4,
        SparseLeaderMode::CrossPass4,
    ] {
        for (i, slot) in global.iter().enumerate() {
            let leader = mode.leader(*slot).unwrap();
            assert!(global[..=i].contains(&leader));
            assert_eq!(mode.leader(leader), Some(leader));
        }
    }
    for idx in 0..24 {
        let n = steps.iter().filter(|l| l.physical == idx).count();
        assert_eq!(n, if (6..18).contains(&idx) { 3 } else { 1 });
    }
}
#[test]
fn seeded_filters_and_padding() {
    let p = SamplingParams {
        seed: 7,
        ..Default::default()
    };
    let (mut a, mut b) = (Sampler::new(p).unwrap(), Sampler::new(p).unwrap());
    let x = [-1., 1., 2.];
    for _ in 0..50 {
        assert_eq!(a.sample(&x), b.sample(&x));
    }
    let mut scores = vec![0.; PADDED_VOCAB as usize];
    scores[VOCAB as usize] = f32::MAX;
    let mut greedy = Sampler::new(SamplingParams {
        temperature: 0.,
        ..p
    })
    .unwrap();
    assert_eq!(greedy.sample(&scores), Ok(0));
    for q in [
        SamplingParams { top_k: 1, ..p },
        SamplingParams { top_p: 0.1, ..p },
    ] {
        assert_eq!(Sampler::new(q).unwrap().sample(&x), Ok(2));
    }
    for q in [
        SamplingParams { top_k: 1025, ..p },
        SamplingParams {
            top_p: f32::NAN,
            ..p
        },
        SamplingParams {
            temperature: f32::INFINITY,
            ..p
        },
        SamplingParams {
            loopcd_omega: 2.1,
            ..p
        },
    ] {
        assert!(Sampler::new(q).is_err());
    }
    assert_eq!(argmax(&[1., f32::NAN]), Err(Error::NonFinite));
    let mut x = [0., 1.];
    contrast(&mut x, &[0., 2.], 2.).unwrap();
    assert_eq!(x, [0., -1.]);
}
#[test]
fn parity_checks_every_logit() {
    let mut r = ParityReport::new(ReferenceEngine::LlamaCppMach, &Fixed);
    let mut a = vec![0.; VOCAB as usize];
    a[1] = 1.;
    assert!(!r.passed);
    r.compare(&a, &a, 0.01).unwrap();
    assert!(r.passed);
    let mut b = a.clone();
    b[0] = 0.051;
    r.compare(&a, &b, 0.01).unwrap();
    assert!(!r.passed);
    assert_eq!(r.exact_argmax_matches, Tokens(2));
    b[0] = 2.;
    r.compare(&a, &b, 0.01).unwrap();
    assert!(!r.passed);
    b[1] = f32::NAN;
    assert!(r.compare(&a, &b, 0.01).is_err());
    assert!(r.compare(&a, &a, 0.011).is_err());
}

#[test]
fn sparse_boundary() {
    use major_metal_runtime::SparseIndexConfig;
    let mut config = SparseIndexConfig {
        enabled: true,
        ivf_clusters: Some(1024),
        ivf_nprobe: Some(128),
        ..Default::default()
    };
    assert!(config.validate().is_ok());
    for (k, p) in [(1, 2), (1025, 128), (1024, 129), (0, 0)] {
        config.ivf_clusters = Some(k);
        config.ivf_nprobe = Some(p);
        assert!(config.validate().is_err())
    }
    config.ivf_clusters = None;
    assert!(config.validate().is_err());
    config.ivf_nprobe = None;
    for k in [0, 257] {
        config.top_k_pages = k;
        assert!(config.validate().is_err())
    }
    config.top_k_pages = 256;
    assert!(config.validate().is_ok());
}
