//! The Node addon of the `rlmesh` npm package; `src/addon.ts` is its other side. Nothing here blocks
//! the JS thread on the network.

use std::time::Duration;

use napi::bindgen_prelude::create_custom_tokio_runtime;
use napi::{Result, tokio};
use napi_derive::napi;
use rlmesh_session::address::{Address, LEASE_GRACE};
use rlmesh_session::sdk::EmbeddedHost;

use crate::errors::{invalid, session_err};

mod advice;
mod call;
mod env;
mod errors;
mod host;
mod model;
mod rate;
mod robot;
mod run;
mod value;

pub use advice::*;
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

#[napi]
pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
