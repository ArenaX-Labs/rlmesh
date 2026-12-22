//! The Node addon of the `rlmesh` npm package (`src/addon.ts` is its other side): environments and
//! models over the `rlmesh` crate, and session hosts, robots and recorders over `rlmesh-session`.
//!
//! Nothing here blocks the JS thread on the network. An error's message starts with a line naming
//! its code, which the wrapper sets on the error it throws.

use std::time::Duration;

use napi::bindgen_prelude::{Float64Array, Uint8Array, create_custom_tokio_runtime};
use napi::{Result, tokio};
use napi_derive::napi;
use rlmesh_session::address::{Address, LEASE_GRACE};
use rlmesh_session::sdk::EmbeddedHost;

use crate::errors::{invalid, session_err};

mod call;
mod env;
mod errors;
mod host;
mod model;
mod rate;
mod robot;
mod run;
mod value;

pub use env::*;
pub use host::*;
pub use model::*;
pub use rate::*;
pub use robot::*;
pub use run::*;

#[napi_derive::module_init]
fn init() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .thread_name("rlmesh-session")
        .enable_all()
        .build()
        .expect("failed to build the rlmesh session runtime");
    create_custom_tokio_runtime(runtime);
}

/// The session at `text`: joined, or hosted in this process when no host answers.
async fn join_or_host(text: &str) -> Result<EmbeddedHost> {
    let address = Address::session(text).map_err(invalid)?;
    EmbeddedHost::start(&address, LEASE_GRACE)
        .await
        .map_err(session_err)
}

fn seconds(seconds: f64) -> Result<Duration> {
    Duration::try_from_secs_f64(seconds)
        .map_err(|_| invalid(format!("{seconds} s is not a duration")))
}

/// The addon's version, which the package checks against its own.
#[napi]
pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// `values` as packed `float16` bytes, for a runtime with no `Float16Array`.
#[napi]
pub fn float16_bytes(values: Float64Array) -> Uint8Array {
    use rlmesh_session::{spec::apply::encode, wire::DType};
    encode(DType::F16, &values).into()
}
