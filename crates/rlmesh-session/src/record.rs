//! In session time, `publish_time` is the capture or send and `log_time` the receipt.

mod capture;
mod reader;
mod rolling;
mod writer;

pub use capture::{QUEUE_BYTES, Recorder};
pub use reader::{
    DecodedSample, Field, LeaseChange, Recorded, RecordedMessage, SampleDecoder, Samples, Summary,
    TopicSummary, decode_samples, read, samples, summarize,
};
pub use rolling::{Rolling, keep};

use std::path::PathBuf;

use crate::SessionError;

#[derive(Debug, thiserror::Error)]
pub enum RecordError {
    #[error("recording {path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("mcap: {0}")]
    Mcap(#[from] mcap::McapError),
    #[error(transparent)]
    Session(#[from] SessionError),
    #[error("the recording writer stopped: {0}")]
    Writer(String),
    #[error(
        "recording {path} is in format {format}; this rlmesh reads format {RECORDING_FORMAT} \
         (upgrade rlmesh)"
    )]
    Format {
        path: PathBuf,
        format: String,
    },
}

/// A file without a format record is format 1.
pub const RECORDING_FORMAT: u32 = 1;

pub const RECORDING_METADATA: &str = "rlmesh.recording";

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RecordStats {
    pub path: PathBuf,
    pub segments: u32,
    pub paused_drops: u64,
    pub overflow_drops: u64,
    pub messages: u64,
    pub channels: u32,
    pub bytes: u64,
    /// Raised when the recorder's session clock steps back, or a message precedes the file's first.
    pub log_time_clamped: u64,
}
