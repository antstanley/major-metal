//! Boundary codes stay stable even when a dependency changes its diagnostics.
use major_metal_core::{BudgetError, CoreError, ports::BackendError};
use major_metal_runtime::{Error, FormatError};
use serde_json::{Value, json};

#[derive(Debug)]
pub enum CliError {
    Input(&'static str),
    Runtime(Error),
    Text(major_metal_text::Error),
    Io(std::io::ErrorKind),
    Update(&'static str),
}
impl CliError {
    pub fn envelope(&self) -> Value {
        let (code, message) = match self {
            Self::Input(message) => ("invalid_argument", message.to_string()),
            Self::Io(kind) => ("io_error", format!("I/O failed ({kind:?})")),
            Self::Update(message) => ("update_failed", (*message).to_string()),
            Self::Text(reason) => ("invalid_text", reason.to_string()),
            Self::Runtime(Error::Budget(BudgetError::ExceedsWiredCap {
                required_bytes,
                cap_bytes,
                suggested_wired_limit_mb,
            })) => {
                let advice = suggested_wired_limit_mb.map_or_else(
                    || "Reduce the workload".to_string(),
                    |mb| format!("Suggested wired limit is {mb} MiB"),
                );
                let needed = required_bytes.0;
                let cap = cap_bytes.0;
                (
                    "memory_budget",
                    format!("Need {needed} bytes, cap is {cap} bytes. {advice}"),
                )
            }
            Self::Runtime(Error::Budget(reason)) => ("memory_budget", reason.to_string()),
            Self::Runtime(Error::Format(FormatError::Unsupported)) => (
                "invalid_format",
                "This is the Neutrino-2 server file. Download neutrino-2-mac.weights instead."
                    .into(),
            ),
            Self::Runtime(Error::Format(reason)) => ("invalid_format", reason.to_string()),
            Self::Runtime(Error::Backend(BackendError::Mapping)) => (
                "mapping_failed",
                "Check the file and writable APFS parent directory".into(),
            ),
            Self::Runtime(Error::Backend(BackendError::Compilation(_))) => {
                ("metal_compile", "Metal shader compilation failed".into())
            }
            Self::Runtime(Error::Context) => {
                ("context_limit", "Increase -c or shorten input".into())
            }
            Self::Runtime(Error::Busy) => ("capacity", "Capacity unavailable".into()),
            Self::Runtime(reason) => ("runtime_error", reason.to_string()),
        };
        assert!(!code.is_empty());
        assert!(!message.is_empty());
        json!({"code":code,"message":message})
    }
}
impl From<Error> for CliError {
    fn from(e: Error) -> Self {
        Self::Runtime(e)
    }
}
impl From<BudgetError> for CliError {
    fn from(e: BudgetError) -> Self {
        Self::Runtime(e.into())
    }
}
impl From<CoreError> for CliError {
    fn from(e: CoreError) -> Self {
        Self::Runtime(e.into())
    }
}
impl From<FormatError> for CliError {
    fn from(e: FormatError) -> Self {
        Self::Runtime(e.into())
    }
}
impl From<major_metal_text::Error> for CliError {
    fn from(e: major_metal_text::Error) -> Self {
        Self::Text(e)
    }
}
impl From<std::io::Error> for CliError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e.kind())
    }
}
impl From<tempfile::PersistError> for CliError {
    fn from(e: tempfile::PersistError) -> Self {
        Self::Io(e.error.kind())
    }
}
impl From<tempfile::PathPersistError> for CliError {
    fn from(e: tempfile::PathPersistError) -> Self {
        Self::Io(e.error.kind())
    }
}
impl From<&'static str> for CliError {
    fn from(s: &'static str) -> Self {
        Self::Input(s)
    }
}
impl From<std::num::TryFromIntError> for CliError {
    fn from(_: std::num::TryFromIntError) -> Self {
        Self::Runtime(Error::Limit)
    }
}

#[test]
fn redaction_and_budget_advice() {
    use major_metal_core::Bytes;
    let error = std::io::Error::other("private data");
    let body = CliError::from(error).envelope();
    assert_eq!(body["code"], "io_error");
    assert!(!body.to_string().contains("private"));
    let update = CliError::Update("BLAKE3 mismatch").envelope();
    assert_eq!(update["code"], "update_failed");
    assert_eq!(update["message"], "BLAKE3 mismatch");
    for hint in [None, Some(6656)] {
        let e = BudgetError::ExceedsWiredCap {
            required_bytes: Bytes(20),
            cap_bytes: Bytes(10),
            suggested_wired_limit_mb: hint,
        };
        let body = CliError::from(e).envelope();
        assert_eq!(body["code"], "memory_budget");
        assert_eq!(body.to_string().contains("6656 MiB"), hint.is_some());
        assert_eq!(body.to_string().contains("Reduce"), hint.is_none());
    }
}
