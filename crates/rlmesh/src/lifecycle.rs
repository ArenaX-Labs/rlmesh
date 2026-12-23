//! Shutdown and bounded-close helpers shared by session servers.
use std::future::Future;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct ShutdownTrigger {
    token: CancellationToken,
    first: Arc<Mutex<Option<(String, Instant)>>>,
}

impl ShutdownTrigger {
    #[doc(hidden)]
    pub fn new() -> Self {
        Self {
            token: CancellationToken::new(),
            first: Arc::new(Mutex::new(None)),
        }
    }

    #[doc(hidden)]
    pub fn trigger(&self, reason: impl Into<String>) -> bool {
        // Held until the token has fired, so whoever returns from here finds it fired.
        let mut first = self.first.lock().expect("shutdown lock poisoned");
        if first.is_some() {
            return false;
        }
        *first = Some((reason.into(), Instant::now()));
        self.token.cancel();
        true
    }

    #[doc(hidden)]
    pub fn token(&self) -> CancellationToken {
        self.token.clone()
    }

    #[doc(hidden)]
    pub async fn cancelled(&self) {
        self.token.cancelled().await;
    }

    #[doc(hidden)]
    pub fn cancelled_owned(&self) -> impl std::future::Future<Output = ()> + Send + 'static {
        self.token.clone().cancelled_owned()
    }

    #[doc(hidden)]
    pub fn reason(&self) -> Option<String> {
        let first = self.first.lock().expect("shutdown lock poisoned");
        first.as_ref().map(|(reason, _)| reason.clone())
    }

    /// `budget` less the time since the trigger fired.
    #[doc(hidden)]
    pub fn left_of(&self, budget: Duration) -> Duration {
        let first = self.first.lock().expect("shutdown lock poisoned");
        let spent = first.as_ref().map(|(_, at)| at.elapsed());
        budget.saturating_sub(spent.unwrap_or_default())
    }
}

impl Default for ShutdownTrigger {
    fn default() -> Self {
        Self::new()
    }
}

#[doc(hidden)]
pub async fn await_close_with_timeout<F, T>(
    close: F,
    close_timeout: Option<Duration>,
) -> Result<T, Duration>
where
    F: Future<Output = T>,
{
    match close_timeout {
        Some(close_timeout) => tokio::time::timeout(close_timeout, close)
            .await
            .map_err(|_| close_timeout),
        None => Ok(close.await),
    }
}
