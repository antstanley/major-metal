use crate::CoreError;
use std::fmt;
use std::hash::{BuildHasher, RandomState};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// Inject both the UTC clock and entropy so deterministic tests need neither.
pub trait IdSource {
    fn unix_ms(&self) -> u64;
    fn entropy(&self) -> u64;
}

/// Process-local UUID generator. IDs are identifiers, never authentication tokens.
pub struct SystemIds;
impl IdSource for SystemIds {
    fn unix_ms(&self) -> u64 {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        assert!(now.as_secs() < 1 << 39);
        assert!(now.as_millis() <= u128::from(u64::MAX));
        now.as_millis().try_into().unwrap_or_default()
    }
    fn entropy(&self) -> u64 {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        assert_ne!(n, u64::MAX);
        let state = RandomState::new();
        let bits = state.hash_one(n);
        debug_assert_eq!(bits, state.hash_one(n));
        bits
    }
}

fn uuid7(source: &impl IdSource) -> u128 {
    let ms = source.unix_ms();
    assert!(ms < 1 << 48);
    let a = u128::from(source.entropy() & 0xfff);
    let b = u128::from(source.entropy() & ((1 << 62) - 1));
    let id = (u128::from(ms) << 80) | (7 << 76) | (a << 64) | (2 << 62) | b;
    assert_eq!((id >> 76) & 15, 7);
    assert_eq!((id >> 62) & 3, 2);
    id
}
macro_rules! ids {
    ($($name:ident => $prefix:literal),*) => {$(
        #[doc = concat!("A typed UUIDv7 with prefix ", $prefix, ".")]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub struct $name(u128);
        impl $name {
            /// Uses a source whose clock is in the UUIDv7 range.
            #[must_use]
            pub fn generate(source:&impl IdSource)->Self {
                let id=uuid7(source);
                assert_eq!(id>>62&3,2);
                assert_eq!(id>>76&15,7);
                Self(id)
            }
        }
        impl fmt::Display for $name {
            fn fmt(&self,f:&mut fmt::Formatter<'_>)->fmt::Result{
                let n=self.0;
                assert_eq!(n>>62&3,2);
                assert_eq!(n>>76&15,7);
                write!(f,concat!($prefix,"_{:08x}-{:04x}-{:04x}-{:04x}-{:012x}"),
                    n>>96,n>>80&65535,n>>64&65535,n>>48&65535,n&0xffff_ffff_ffff)
            }
        }
    )*};
}
ids!(DeviceId=>"dev", BudgetId=>"bud", ModelId=>"mdl", TokenizerId=>"tok",
SessionId=>"ses",DispatchId=>"dsp",ParityId=>"par",CartridgeId=>"ikv",PrefixId=>"pfx",
IndexId=>"irx",GenerationId=>"gen",ChatId=>"chk");

/// Gregorian UTC time, limited to four-digit years and nonnegative Unix timestamps.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Timestamp(pub(crate) String);
impl Timestamp {
    /// Converts milliseconds without platform-specific timezone dependencies.
    pub fn from_ms(ms: u64) -> Result<Self, CoreError> {
        const DAY_MS: u64 = 86_400_000;
        const YEAR_10000_MS: u64 = 253_402_300_800_000;
        if ms >= YEAR_10000_MS {
            return Err(CoreError::InvalidTime);
        }
        let mut days = ms / DAY_MS;
        let mut year = 1970;
        let mut feb = 28;
        for y in 1970..10000 {
            let leap = y % 4 == 0 && (y % 100 != 0 || y % 400 == 0);
            let len = if leap { 366 } else { 365 };
            if days < len {
                year = y;
                feb = len - 337;
                break;
            }
            days -= len;
        }
        let mut month = 1;
        for len in [31, feb, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31] {
            if days < len {
                break;
            }
            month += 1;
            days -= len;
        }
        assert!(month <= 12);
        assert!(days < 31);
        let s = ms / 1000;
        Ok(Self(format!(
            "{year:04}-{month:02}-{:02}T{:02}:{:02}:{:02}.{:03}Z",
            days + 1,
            s / 3600 % 24,
            s / 60 % 60,
            s % 60,
            ms % 1000
        )))
    }
}
impl fmt::Display for Timestamp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        assert!(self.0.ends_with('Z'));
        assert_eq!(self.0.len(), 24);
        f.write_str(&self.0)
    }
}
