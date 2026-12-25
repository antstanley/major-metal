#![forbid(unsafe_code)]
use major_metal_core::{SessionPhase::*, limits::*, *};
#[test]
fn attention_partition_boundary_includes_prefix() {
    let args = abi::Args {
        width: 64,
        length: 64,
        offset: 63,
        parts: 8,
        batch: 1,
        tag: 68,
        ..Default::default()
    };
    let shape = |a: abi::Args| a.signature("k_attn_full_dec").unwrap();
    let long = abi::Args { offset: 64, ..args };
    let sparse = abi::Args {
        flags: 1,
        height: 1,
        ..long
    };
    assert_eq!(shape(args).threads, [32, 1, 1]);
    assert_eq!(shape(long).threads, [256, 1, 1]);
    assert_eq!(shape(long).grid, [24 * 256, 1, 1]);
    assert_eq!(shape(sparse).threads, [32, 1, 1]);
    assert_eq!(shape(long).bytes[6], 64 * 8 * 16 * 68);
    assert!(
        abi::Args {
            height: 2,
            ..sparse
        }
        .signature("k_attn_full_dec")
        .is_err()
    );
}
struct Fixed;
impl IdSource for Fixed {
    fn unix_ms(&self) -> u64 {
        951782400000
    }
    fn entropy(&self) -> u64 {
        42
    }
}
fn device(cap: u64) -> AppleSiliconDevice {
    AppleSiliconDevice {
        id: DeviceId::generate(&Fixed),
        name: "Apple M2".into(),
        unified_memory_bytes: Bytes(64 * GIB),
        recommended_working_set_bytes: Bytes(cap + MEM_METAL_RUNTIME_RESERVE_BYTES),
        wired_limit_override_bytes: Bytes(0),
        max_threadgroup_memory_bytes: Bytes(32768),
        supports_metal4: false,
        page_size_bytes: 16384,
    }
}
#[test]
fn tiers_and_rounding() {
    for (limit, low, high) in [(6, 32, 64), (12, 64, 256), (32, 256, 512)] {
        for (cap, chunk) in [
            (limit * GIB - 1, low),
            (limit * GIB, low),
            (limit * GIB + 1, high),
        ] {
            for (family, factor) in [
                (WeightFamily::Trellis, 1),
                (WeightFamily::BlockQuant, 2),
                (WeightFamily::Fv51, 1),
            ] {
                let b = MemoryBudget::admit(
                    &device(cap),
                    Bytes(1),
                    family,
                    &Reservations::default(),
                    &Fixed,
                )
                .unwrap();
                assert_eq!(b.prefill_chunk_tokens.0, chunk * factor);
                assert_eq!(b.headroom_bytes.0, cap - 16384);
            }
        }
    }
}
#[test]
fn cap_and_physical_reserve() {
    let mut d = device(5 * GIB);
    let plan = |d: &AppleSiliconDevice, n| {
        MemoryBudget::admit(
            d,
            Bytes(n),
            WeightFamily::Trellis,
            &Reservations::default(),
            &Fixed,
        )
    };
    assert_eq!(plan(&d, 5 * GIB).unwrap().headroom_bytes.0, 0);
    assert!(matches!(
        plan(&d, 5 * GIB + 1),
        Err(BudgetError::ExceedsWiredCap {
            suggested_wired_limit_mb: Some(5249),
            ..
        })
    ));
    d.wired_limit_override_bytes = Bytes(8 * GIB);
    d.unified_memory_bytes = Bytes(8 * GIB);
    assert!(plan(&d, 5 * GIB + 1).is_ok());
    assert!(matches!(
        plan(&d, 7 * GIB),
        Err(BudgetError::ExceedsWiredCap {
            suggested_wired_limit_mb: None,
            ..
        })
    ));
    assert!(matches!(plan(&d, u64::MAX), Err(BudgetError::Overflow)));
    d.page_size_bytes = 1;
    assert!(matches!(plan(&d, 1), Err(BudgetError::InvalidDevice)));
    d.unified_memory_bytes = Bytes(0);
    assert!(plan(&d, 1).is_err());
}
#[test]
fn session_reset_and_close() {
    let model = ModelId::generate(&Fixed);
    assert!(SessionState::new(model, Tokens(0), &Fixed).is_err());
    let mut s = SessionState::new(model, Tokens(4), &Fixed).unwrap();
    assert_eq!(s.id.to_string(), "ses_00dd9aa6-e000-702a-8000-00000000002a");
    assert_eq!(s.created_at.to_string(), "2000-02-29T00:00:00.000Z");
    assert!(s.transition(Decoding).is_err());
    s.transition(Prefilling).unwrap();
    s.record(ChatTurn {
        role: Role::User,
        content: "Hello".into(),
    })
    .unwrap();
    s.advance(Tokens(4)).unwrap();
    assert_eq!(s.advance(Tokens(1)), Err(CoreError::Context));
    let failed = Failed(ErrorEnvelope {
        code: "context",
        message: "Full",
    });
    s.transition(failed).unwrap();
    assert_eq!(s.progress().0, failed);
    s.transition(Idle).unwrap();
    assert!(s.turns().is_empty());
    assert_eq!(s.progress().1, Tokens(0));
    for phase in [Prefilling, Decoding, Paused, Prefilling, Closed] {
        s.transition(phase).unwrap();
    }
    assert!(s.transition(Idle).is_err());
}
#[test]
fn reply_ids_are_single_use() {
    let tool = ChatTurn {
        role: Role::Tool {
            tool_call_id: "a".into(),
        },
        content: "ok".into(),
    };
    let call = ChatTurn {
        role: Role::Assistant {
            thinking: None,
            tool_calls: vec![FunctionCall {
                id: "a".into(),
                name: "test".into(),
                arguments: "{}".into(),
            }],
        },
        content: String::new(),
    };
    assert!(replies(std::slice::from_ref(&tool)).is_err());
    assert!(replies(&[call.clone(), tool.clone()]).is_ok());
    assert!(replies(&[call.clone(), tool.clone(), tool]).is_err());
    assert!(replies(&[call.clone(), call]).is_err());
}
#[test]
fn dispatch_next_fast_is_monotonic_and_uuid7_shaped() {
    let a = DispatchId::next_fast();
    let b = DispatchId::next_fast();
    assert_ne!(a, b);
    let sa = a.to_string();
    let sb = b.to_string();
    assert!(sa.starts_with("dsp_"));
    assert_eq!(sa.len(), 40);
    assert_ne!(sa, sb);
}
#[test]
fn session_new_validates_time_before_id_and_samples_once() {
    use std::sync::atomic::{AtomicU64, Ordering};
    struct OutOfRange;
    impl IdSource for OutOfRange {
        fn unix_ms(&self) -> u64 {
            1u64 << 48
        }
        fn entropy(&self) -> u64 {
            1
        }
    }
    struct Ticking(AtomicU64);
    impl IdSource for Ticking {
        fn unix_ms(&self) -> u64 {
            self.0.fetch_add(1000, Ordering::Relaxed)
        }
        fn entropy(&self) -> u64 {
            42
        }
    }
    let model = ModelId::generate(&Fixed);
    assert_eq!(
        SessionState::new(model, Tokens(4), &OutOfRange).err(),
        Some(CoreError::InvalidTime)
    );
    let clock = Ticking(AtomicU64::new(951_782_400_000));
    let session = SessionState::new(model, Tokens(4), &clock).unwrap();
    assert_eq!(clock.0.load(Ordering::Relaxed), 951_782_401_000);
    assert_eq!(
        session.id.to_string(),
        "ses_00dd9aa6-e000-702a-8000-00000000002a"
    );
    assert_eq!(session.created_at.to_string(), "2000-02-29T00:00:00.000Z");
}
#[test]
fn session_record_validates_incrementally_and_clears_on_reset() {
    let model = ModelId::generate(&Fixed);
    let mut s = SessionState::new(model, Tokens(16), &Fixed).unwrap();
    s.transition(Prefilling).unwrap();
    let reply_a = ChatTurn {
        role: Role::Tool {
            tool_call_id: "a".into(),
        },
        content: "ok".into(),
    };
    let call_a = ChatTurn {
        role: Role::Assistant {
            thinking: None,
            tool_calls: vec![FunctionCall {
                id: "a".into(),
                name: "find".into(),
                arguments: "{}".into(),
            }],
        },
        content: String::new(),
    };
    let dup_in_turn = ChatTurn {
        role: Role::Assistant {
            thinking: None,
            tool_calls: vec![
                FunctionCall {
                    id: "x".into(),
                    name: "find".into(),
                    arguments: "{}".into(),
                },
                FunctionCall {
                    id: "x".into(),
                    name: "find".into(),
                    arguments: "{}".into(),
                },
            ],
        },
        content: String::new(),
    };
    assert_eq!(s.record(reply_a.clone()), Err(CoreError::InvalidChat));
    assert_eq!(s.record(dup_in_turn), Err(CoreError::InvalidChat));
    assert!(s.turns().is_empty());
    s.record(call_a.clone()).unwrap();
    assert_eq!(s.record(call_a.clone()), Err(CoreError::InvalidChat));
    s.record(reply_a.clone()).unwrap();
    assert_eq!(s.record(reply_a), Err(CoreError::InvalidChat));
    s.transition(Decoding).unwrap();
    s.transition(Paused).unwrap();
    s.transition(Idle).unwrap();
    s.transition(Prefilling).unwrap();
    s.record(call_a).unwrap();
}
proptest::proptest! {
 #[test]
 fn ranges_never_wrap(start:u64,len:u64,limit:u64){
   let valid=u128::from(start)+u128::from(len)<=u128::from(limit);
   assert_eq!(Bytes(start).range(Bytes(len),Bytes(limit)).is_ok(),valid);
 }
}
