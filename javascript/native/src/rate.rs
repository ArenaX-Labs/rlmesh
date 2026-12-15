use std::sync::Arc;

use napi::{Result, tokio};
use napi_derive::napi;
use rlmesh_session::controller::sleep_until;
use rlmesh_session::sdk;
use rlmesh_session::{Clock, SystemMonotonicClock};

use crate::errors::{exception, invalid};
use crate::seq;

/// A fixed-rate loop timer on `process.hrtime.bigint()`: `sleep()` resolves
/// when the next period starts (a coarse sleep, then a short spin, off the
/// JS thread). A tick more than a period late skips the missed ones rather
/// than bursting.
#[napi]
pub struct NativeRate {
    rate: Arc<sdk::Rate>,
}

#[napi]
impl NativeRate {
    #[napi(constructor)]
    pub fn new(hz: f64) -> Result<Self> {
        Ok(Self {
            rate: Arc::new(sdk::Rate::new(hz).map_err(invalid)?),
        })
    }

    #[napi]
    pub async fn sleep(&self) -> Result<i64> {
        let clock = SystemMonotonicClock;
        let (next, late) = self.rate.next(clock.now_ns());
        tokio::task::spawn_blocking(move || sleep_until(|| clock.now_ns(), next))
            .await
            .map_err(|e| exception(e.to_string()))?;
        Ok(late)
    }

    #[napi(getter)]
    pub fn missed(&self) -> i64 {
        seq(self.rate.missed())
    }
}
