use std::time::Duration;

use napi::Result;
use napi_derive::napi;
use rlmesh_session::address::Address;
use rlmesh_session::sdk::EmbeddedHost;

use crate::errors::{invalid, session_err};

#[napi]
pub struct NativeHost {
    host: EmbeddedHost,
}

#[napi]
pub async fn open_host(address: String, lease_grace_ms: u32) -> Result<NativeHost> {
    let address = Address::session(&address).map_err(|e| invalid(e.to_string()))?;
    let grace = Duration::from_millis(u64::from(lease_grace_ms));
    let host = EmbeddedHost::start(&address, grace)
        .await
        .map_err(session_err)?;
    Ok(NativeHost { host })
}

#[napi]
impl NativeHost {
    /// `{ip}:{port}[/{session}]#{key}`: what participants connect to. The
    /// key is a credential (its holder attaches as device `local`).
    #[napi(getter)]
    pub fn address(&self) -> String {
        self.host.address().invite()
    }

    #[napi]
    pub async fn close(&self) -> Result<()> {
        self.host.close().await.map_err(session_err)
    }
}
