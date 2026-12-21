use napi::{Result, tokio};
use napi_derive::napi;
use rlmesh_session::controller::sleep_until;
use rlmesh_session::record::RecordError;
use rlmesh_session::sdk::{self, EmbeddedHost};
use rlmesh_session::{Clock, SystemMonotonicClock};

use crate::errors::{invalid, session, session_err};
use crate::{place, seconds};

/// A session host in this process.
#[napi]
pub struct NativeHost(EmbeddedHost);

#[napi]
pub async fn open_host(address: String) -> Result<NativeHost> {
    Ok(NativeHost(place(&address).await?))
}

#[napi]
impl NativeHost {
    #[napi(getter)]
    pub fn address(&self) -> String {
        self.0.address().invite()
    }

    #[napi]
    pub async fn close(&self) -> Result<()> {
        self.0.close().await.map_err(session_err)
    }
}

fn record_err(err: RecordError) -> napi::Error {
    match err {
        RecordError::Session(err) => session_err(err),
        other => session(other),
    }
}

#[napi(object)]
pub struct RecordStats {
    pub messages: i64,
    pub bytes: i64,
}

/// An observer writing a session to an MCAP file.
#[napi]
pub struct NativeRecorder {
    recorder: tokio::sync::Mutex<Option<rlmesh_session::record::Recorder>>,
    session: EmbeddedHost,
}

#[napi]
pub async fn start_recorder(
    address: String,
    path: String,
    name: String,
    timeout: f64,
) -> Result<NativeRecorder> {
    let session = place(&address).await?;
    let recorder = sdk::start_recorder(session.address(), &path, &name, seconds(timeout)?)
        .await
        .map_err(record_err)?;
    Ok(NativeRecorder {
        recorder: tokio::sync::Mutex::new(Some(recorder)),
        session,
    })
}

#[napi]
impl NativeRecorder {
    #[napi]
    pub async fn close(&self) -> Result<Option<RecordStats>> {
        let Some(recorder) = self.recorder.lock().await.take() else {
            return Ok(None);
        };
        let finished = sdk::finish_recorder(recorder).await.map_err(record_err);
        // A session hosted here stops even when finishing the file failed.
        let stopped = self.session.close().await.map_err(session_err);
        let stats = finished?;
        stopped.map(|()| {
            Some(RecordStats {
                messages: stats.messages as i64,
                bytes: stats.bytes as i64,
            })
        })
    }
}

/// A fixed-rate timer that waits off the JS thread: a coarse sleep, then a short spin.
#[napi]
pub struct NativeRate(sdk::Rate);

#[napi]
impl NativeRate {
    #[napi(constructor)]
    pub fn new(hz: f64) -> Result<Self> {
        sdk::Rate::new(hz).map(Self).map_err(invalid)
    }

    /// Waits for the next period; how late this call was, in ms.
    #[napi]
    pub async fn sleep(&self) -> Result<f64> {
        let clock = SystemMonotonicClock;
        let (next, late) = self.0.next(clock.now_ns());
        tokio::task::spawn_blocking(move || sleep_until(|| clock.now_ns(), next))
            .await
            .map_err(session)?;
        Ok(late as f64 * 1e-6)
    }
}
