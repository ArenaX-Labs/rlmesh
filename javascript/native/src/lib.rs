//! Node-API bindings for real-time sessions (protocol v2): an embedded session host, a robot, a bound
//! controller on its robot's clock and an MCAP recorder. The `rlmesh` npm package wraps them (`src/native.ts`).
//!
//! Nothing here blocks the JS thread on the network: verbs that wait are `async` and run on the session
//! runtime; `publish`, `due`, `observe` and `send` never wait. The run loop has a blocking thread of its own
//! and hands each start to JS through a threadsafe function; JS answers with [`NativeController::reply`].
//!
//! An error's message starts with a line naming its kind as JSON
//! (`rlmesh:{"kind":"SessionRefused","status":"LEASE_BUSY"}`); the wrapper turns it into one of its error classes.

use std::time::Duration;

use napi::bindgen_prelude::{BigInt, create_custom_tokio_runtime};
use napi::{Result, tokio};
use napi_derive::napi;
use rlmesh_session::address::{Address, LEASE_GRACE};
use rlmesh_session::sdk::{self, EmbeddedHost};
use rlmesh_session::wire::PriorityClass;

use crate::errors::{invalid, session_err};

mod controller;
mod errors;
mod health;
mod host;
mod observation;
mod rate;
mod recorder;
mod robot;
mod stats;
mod values;

pub use controller::{
    ActionInfo, BindOptions, HeldLease, NativeController, NativeStep, RunEventInfo, SentChunk,
    StepEntry, bind_controller,
};
pub use errors::RefusalInfo;
pub use health::{
    EdgeClockRefusal, EdgeStats, HealthClockRefusal, HealthLink, HealthPublished, HealthRun,
    HealthSeen, ModeCount, RejectionCount, SessionHealth,
};
pub use host::{NativeHost, open_host};
pub use observation::{EntrySeqs, InputAge, InputPadding, NativeObservation, StreamSeqs};
pub use rate::NativeRate;
pub use recorder::{
    LeaseChange, NativeRecorder, RecordStats, RecordingSummary, TopicSummary, read_recording,
    start_recorder,
};
pub use robot::{DueTick, Handover, InputSeqs, NativeRobot, connect_robot};
pub use stats::{EpisodeStats, InputStats, LockstepStats, RunStats, SkipCount};
pub use values::{CommandInfo, EntryValue, FieldInfo, PartInfo, TensorData};

#[napi_derive::module_init]
fn init() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .thread_name("rlmesh-session")
        .enable_all()
        .build()
        .expect("failed to build the rlmesh session runtime");
    create_custom_tokio_runtime(runtime);
}

/// The session a session address (`[host/][session]`) names: joined, or hosted in this process when no host
/// answers (`""`: the local host on the well-known port; a loopback `:port`: that port). Joining it puts capture
/// times on `CLOCK_MONOTONIC`, `process.hrtime.bigint()`'s clock.
async fn place(text: &str) -> Result<EmbeddedHost> {
    let address = Address::session(text).map_err(|e| invalid(e.to_string()))?;
    EmbeddedHost::start(&address, LEASE_GRACE)
        .await
        .map_err(session_err)
}

/// The addon's version, its crate's: the package refuses an addon whose
/// version is not its own (a stale local build).
#[napi]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

fn timeout(seconds: f64) -> Result<Duration> {
    Duration::try_from_secs_f64(seconds)
        .map_err(|_| invalid(format!("timeout {seconds} is not a duration")))
}

fn priority(name: &str) -> Result<PriorityClass> {
    sdk::priority(name).map_err(invalid)
}

fn ns(value: &BigInt, what: &str) -> Result<i64> {
    match value.get_i64() {
        (ns, true) => Ok(ns),
        _ => Err(invalid(format!("{what}: out of range for nanoseconds"))),
    }
}

fn seq(value: u64) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}
