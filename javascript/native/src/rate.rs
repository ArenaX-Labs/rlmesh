use napi::{Result, tokio};
use napi_derive::napi;
use rlmesh_session::controller::sleep_until;
use rlmesh_session::{Clock, SystemMonotonicClock, sdk};

use crate::errors::{failed, invalid};

/// A fixed-rate timer that waits off the JS thread: a coarse sleep, then a short spin.
#[napi]
pub struct NativeRate(sdk::Rate);

#[napi]
impl NativeRate {
    #[napi(constructor)]
    pub fn new(hz: f64) -> Result<Self> {
        sdk::Rate::new(hz).map(Self).map_err(invalid)
    }

    /// Waits for the next period.
    #[napi]
    pub async fn sleep(&self) -> Result<()> {
        let clock = SystemMonotonicClock;
        let (next, _) = self.0.next(clock.now_ns());
        tokio::task::spawn_blocking(move || sleep_until(|| clock.now_ns(), next))
            .await
            .map_err(failed)
    }
}
