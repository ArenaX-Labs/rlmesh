//! Clock domains and NTP-style offset estimation.

use std::sync::Arc;
use std::time::{Duration, Instant};

/// The offset estimator is sans-IO and lives in `rlmesh-protocol`.
pub use rlmesh_protocol::clock::{OffsetEstimate, OffsetEstimator, OffsetEstimatorConfig};

pub(crate) fn deadline_after(timeout: Duration) -> tokio::time::Instant {
    const FAR: Duration = Duration::from_secs(30 * 365 * 24 * 3600);
    let now = tokio::time::Instant::now();
    now.checked_add(timeout).unwrap_or_else(|| now + FAR)
}

pub(crate) fn elapsed(now_ns: i64, since_ns: i64) -> Duration {
    Duration::from_nanos(u64::try_from(now_ns.saturating_sub(since_ns)).unwrap_or(0))
}

pub(crate) fn nanos(duration: Duration) -> i64 {
    i64::try_from(duration.as_nanos()).unwrap_or(i64::MAX)
}

/// A monotonic clock in nanoseconds. Each participant owns one clock domain.
pub trait Clock: Send + Sync + 'static {
    /// The current time in this clock domain, in nanoseconds.
    fn now_ns(&self) -> i64;
}

/// `std::time::Instant` measured from an anchor, plus a fixed shift.
///
/// The shift lets one process host several clock domains with known offsets between them;
/// production participants use [`MonotonicClock::new`].
#[derive(Clone, Debug)]
pub struct MonotonicClock {
    anchor: Instant,
    shift_ns: i64,
}

impl MonotonicClock {
    /// A clock anchored now, reading 0 at creation.
    pub fn new() -> Self {
        Self::with_anchor(Instant::now(), 0)
    }

    /// Reads `anchor.elapsed() + shift_ns`: two clocks sharing an anchor differ
    /// by exactly the difference of their shifts.
    pub fn with_anchor(anchor: Instant, shift_ns: i64) -> Self {
        Self { anchor, shift_ns }
    }

    /// As a shared trait object.
    pub fn shared(self) -> Arc<dyn Clock> {
        Arc::new(self)
    }
}

impl Default for MonotonicClock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock for MonotonicClock {
    fn now_ns(&self) -> i64 {
        let elapsed = i64::try_from(self.anchor.elapsed().as_nanos()).unwrap_or(i64::MAX);
        elapsed.saturating_add(self.shift_ns)
    }
}

/// The host's raw `CLOCK_MONOTONIC`: one clock domain shared by every
/// process on a machine, so cross-process latencies on one host need no
/// offset estimation (benchmarks, co-located edge and controller). Off Unix
/// it falls back to a per-process clock.
#[derive(Clone, Copy, Debug, Default)]
pub struct SystemMonotonicClock;

impl SystemMonotonicClock {
    /// As a shared trait object.
    pub fn shared(self) -> Arc<dyn Clock> {
        Arc::new(self)
    }
}

#[cfg(feature = "test-clock")]
static SLOWER: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(1);

/// Runs every [`SystemMonotonicClock`] of this process `times` slower than the machine's, so that
/// each deadline of a host, a robot and a run under test is that much further away. Call it
/// before the first of them starts.
#[cfg(feature = "test-clock")]
pub fn slow_down(times: i64) {
    SLOWER.store(times, std::sync::atomic::Ordering::Relaxed);
}

impl Clock for SystemMonotonicClock {
    fn now_ns(&self) -> i64 {
        let now_ns = machine_ns();
        #[cfg(feature = "test-clock")]
        let now_ns = now_ns / SLOWER.load(std::sync::atomic::Ordering::Relaxed);
        now_ns
    }
}

#[cfg(unix)]
fn machine_ns() -> i64 {
    read_ns(libc::CLOCK_MONOTONIC)
}

/// How long the machine has been suspended since it started, on a system whose monotonic clock
/// does not count it (Linux). Elsewhere that clock runs on, and this is 0.
pub(crate) fn suspended_ns() -> i64 {
    // A stop of this process between the two reads would look like a suspend.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    loop {
        let before = read_ns(libc::CLOCK_MONOTONIC);
        let since_boot = read_ns(libc::CLOCK_BOOTTIME);
        let after = read_ns(libc::CLOCK_MONOTONIC);
        if after - before < 10_000_000 {
            return since_boot - after;
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    0
}

#[cfg(unix)]
// clock_gettime into a local timespec; the field types differ by target
// (`time_t` is 32 bits on some), hence the widening conversions.
#[allow(unsafe_code, clippy::useless_conversion)]
fn read_ns(clock: libc::clockid_t) -> i64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid, writable timespec and `clock` is always available on the
    // platforms this crate builds for.
    let rc = unsafe { libc::clock_gettime(clock, &raw mut ts) };
    debug_assert_eq!(rc, 0);
    i64::from(ts.tv_sec)
        .saturating_mul(1_000_000_000)
        .saturating_add(i64::from(ts.tv_nsec))
}

#[cfg(not(unix))]
fn machine_ns() -> i64 {
    use std::sync::OnceLock;
    static ANCHOR: OnceLock<Instant> = OnceLock::new();
    let anchor = ANCHOR.get_or_init(Instant::now);
    i64::try_from(anchor.elapsed().as_nanos()).unwrap_or(i64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clocks_sharing_an_anchor_differ_by_their_shift() {
        let anchor = Instant::now();
        let a = MonotonicClock::with_anchor(anchor, 0);
        let b = MonotonicClock::with_anchor(anchor, -3_000_000_000);
        let (ta, tb) = (a.now_ns(), b.now_ns());
        let diff = ta - tb;
        assert!((2_990_000_000..=3_000_000_000).contains(&diff), "{diff}");
    }
}
