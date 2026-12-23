use napi::{Result, tokio};
use napi_derive::napi;
use rlmesh_session::record::RecordError;
use rlmesh_session::sdk::{self, EmbeddedHost};

use crate::errors::{failed, session_err};
use crate::{join_or_host, seconds};

/// A session host in this process.
#[napi]
pub struct NativeHost(EmbeddedHost);

#[napi]
pub async fn open_host(address: String) -> Result<NativeHost> {
    Ok(NativeHost(join_or_host(&address).await?))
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
        other => failed(other),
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
    let session = join_or_host(&address).await?;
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
    pub async fn close(&self) -> Result<RecordStats> {
        let recorder = self.recorder.lock().await.take();
        let recorder = recorder.ok_or_else(|| failed("the recording is closed"))?;
        let finished = sdk::finish_recorder(recorder).await.map_err(record_err);
        // A session hosted here stops even when finishing the file failed.
        let stopped = self.session.close().await.map_err(session_err);
        let stats = finished?;
        stopped.map(|()| RecordStats {
            messages: stats.messages as i64,
            bytes: stats.bytes as i64,
        })
    }
}
