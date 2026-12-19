use std::sync::Mutex;

use napi::bindgen_prelude::BigInt;
use napi::{Result, tokio};
use napi_derive::napi;
use rlmesh_session::record::Recorder;
use rlmesh_session::sdk::{self, EmbeddedHost};

use crate::errors::{exception, record_err, session_err};
use crate::{place, seq, timeout};

#[napi(object)]
pub struct RecordStats {
    pub path: String,
    pub messages: i64,
    pub channels: u32,
    pub bytes: i64,
    pub log_time_clamped: i64,
}

#[napi]
pub struct NativeRecorder {
    path: String,
    recorder: Mutex<Option<Recorder>>,
    session: EmbeddedHost,
}

/// Attaches as observer `name` to the session `address` names, placed by
/// the hosting rule, and starts recording every stream, chunk and authority
/// change of the session into a new MCAP file at `path`.
#[napi]
pub async fn start_recorder(
    address: String,
    path: String,
    name: String,
    timeout_s: f64,
) -> Result<NativeRecorder> {
    let wait = timeout(timeout_s)?;
    let session = place(&address).await?;
    let recorder = sdk::start_recorder(session.address(), &path, &name, wait)
        .await
        .map_err(record_err)?;
    Ok(NativeRecorder {
        path,
        recorder: Mutex::new(Some(recorder)),
        session,
    })
}

#[napi]
impl NativeRecorder {
    #[napi(getter)]
    pub fn path(&self) -> String {
        self.path.clone()
    }

    /// Stops recording and finishes the file (a session hosted here
    /// stops); none when already closed.
    #[napi]
    pub async fn close(&self) -> Result<Option<RecordStats>> {
        let taken = self.recorder.lock().map(|mut r| r.take()).unwrap_or(None);
        let Some(recorder) = taken else {
            return Ok(None);
        };
        let finished = sdk::finish_recorder(recorder).await.map_err(record_err);
        // A session hosted here stops even when finishing the file failed.
        let stopped = self.session.close().await.map_err(session_err);
        let stats = finished?;
        stopped?;
        Ok(Some(RecordStats {
            path: stats.path.to_string_lossy().into_owned(),
            messages: seq(stats.messages),
            channels: stats.channels,
            bytes: seq(stats.bytes),
            log_time_clamped: seq(stats.log_time_clamped),
        }))
    }
}

#[napi(object)]
pub struct TopicSummary {
    pub topic: String,
    pub schema: String,
    pub channels: u32,
    pub messages: i64,
    pub first_log_ns: BigInt,
    pub last_log_ns: BigInt,
    pub log_time_monotonic: bool,
    pub publish_time_monotonic: bool,
    pub undecodable: i64,
}

#[napi(object)]
pub struct LeaseChange {
    pub log_ns: BigInt,
    pub part: String,
    pub holder: Option<String>,
    pub priority: Option<String>,
    pub token: Option<BigInt>,
}

#[napi(object)]
pub struct RecordingSummary {
    pub messages: i64,
    pub metadata: Vec<String>,
    pub topics: Vec<TopicSummary>,
    pub leases: Vec<LeaseChange>,
}

/// Reads a recording back (off the JS thread): messages per topic, time
/// ordering, the lease timeline.
#[napi]
pub async fn read_recording(path: String) -> Result<RecordingSummary> {
    let summary = tokio::task::spawn_blocking(move || rlmesh_session::record::summarize(&path))
        .await
        .map_err(|e| exception(e.to_string()))?
        .map_err(record_err)?;
    Ok(RecordingSummary {
        messages: seq(summary.messages),
        metadata: summary.metadata,
        topics: summary
            .topics
            .into_iter()
            .map(|t| TopicSummary {
                topic: t.topic,
                schema: t.schema,
                channels: t.channels,
                messages: seq(t.messages),
                first_log_ns: BigInt::from(t.first_log_ns),
                last_log_ns: BigInt::from(t.last_log_ns),
                log_time_monotonic: t.log_time_monotonic,
                publish_time_monotonic: t.publish_time_monotonic,
                undecodable: seq(t.undecodable),
            })
            .collect(),
        leases: summary
            .leases
            .into_iter()
            .map(|l| LeaseChange {
                log_ns: BigInt::from(l.log_ns),
                part: l.part,
                holder: l.holder,
                priority: l.priority,
                token: l.token.map(BigInt::from),
            })
            .collect(),
    })
}
