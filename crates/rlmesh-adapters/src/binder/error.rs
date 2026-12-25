/// Match on this, not on the message, which may change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ErrorCode {
    InvalidTag,
    Duplicate,
    MissingRole,
    DimMismatch,
    EncodingMismatch,
    SliceOutOfRange,
    MissingWidth,
    Unsupported,
    UntrustedEntrypoint,
    FrameMismatch,
    RenderMismatch,
    /// The env or model is newer than this build: the fix is to upgrade, unlike for
    /// [`MissingRole`](Self::MissingRole).
    UnsupportedKind,
    LabelMismatch,
    ProvenanceMismatch,
    Ambiguous,
    ActionRoleOnObservation,
    ConventionMismatch,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{message}")]
pub struct Error {
    pub code: ErrorCode,
    pub message: String,
}

impl Error {
    pub fn new(code: ErrorCode, message: String) -> Self {
        Self { code, message }
    }
}
