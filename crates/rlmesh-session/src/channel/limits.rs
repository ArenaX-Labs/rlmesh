//! A peer is alive as long as it sends. Each limit says what breaks when it is lower. The idle
//! timeout is for a peer whose link lives and whose application does not.

use std::time::Duration;

use super::core::PART_BYTES;
use crate::crypto::sealed::OVERHEAD;
use crate::transport::{GuardLimits, TransportTuning};

/// TCP sends again after 0.2, 0.6, 1.4, 3 and 6.2 s: lower, a gap of 5 s in the link ends a
/// healthy run.
pub(super) const LEASE: Duration = Duration::from_secs(12);

/// One every 3 s: with fewer, a single late one looks like silence.
pub(super) const KEEP_ALIVES: u32 = 4;

/// Before [`LEASE`], so no send still waits when Zenoh closes the link ([`PART_WAIT`]).
pub(super) const SILENCE: Duration = Duration::from_secs(10);

/// Lower, it cuts a healthy peer whose acknowledgements wait behind its own large request.
pub(super) const STALL: Duration = Duration::from_secs(10);

/// The kernel does not count what the peer sends: lower, it cuts the peers [`STALL`] spares.
pub(super) const UNACKNOWLEDGED: Duration = Duration::from_secs(30);

const _: () = assert!(SILENCE.as_secs() < LEASE.as_secs(), "the guard first");
const _: () = assert!(LEASE.as_secs() / (KEEP_ALIVES as u64) * 2 < SILENCE.as_secs());
const _: () = assert!(UNACKNOWLEDGED.as_secs() > LEASE.as_secs(), "a backstop");

/// While Zenoh closes a link that a send still waits on, nothing leaves the process on any link:
/// higher, one client that is gone silences the server for the others beyond their [`SILENCE`].
/// Lower, a part needs more than 2 Mbit/s. A gap of 2 s can already end a run during a large
/// answer.
///
/// A send that took all of it may have waited behind another client's: its own may well live.
pub(super) const PART_WAIT: Duration = Duration::from_secs(5);

const _: () = assert!(PART_BYTES as u64 / PART_WAIT.as_secs() < 1 << 18);

/// In bytes a second. A request goes whole: one of the default limit gets 69 s.
const FLOOR_RATE: u64 = 1 << 20;
const BLOCK_MARGIN: Duration = Duration::from_secs(5);
const MAX_BLOCK_WAIT: Duration = Duration::from_secs(600);

/// A camera frame's worth: a larger message allocates and zeroes the rest each time.
const RECEIVE_BUFFERS: usize = 1 << 20;

/// A server killed during a large request can end its client's other connections for as long.
pub(super) fn request_wait(limit: u32) -> Duration {
    let sealed = u64::from(limit) + OVERHEAD as u64;
    let transfer = Duration::from_millis(sealed.saturating_mul(1000) / FLOOR_RATE);
    (BLOCK_MARGIN + transfer).min(MAX_BLOCK_WAIT)
}

/// A large request holds back the keep-alives behind it, so its moving bytes count as the peer
/// heard for as long as its push may take, and no longer: a peer that answers nothing must still
/// end. Bytes a proxy has already taken do not show.
pub(super) fn hold_ns(limit: u32) -> u64 {
    u64::try_from(request_wait(limit).as_nanos()).unwrap_or(u64::MAX)
}

pub(crate) fn tuning(wait: Duration) -> TransportTuning {
    TransportTuning {
        lease: LEASE,
        keep_alive: KEEP_ALIVES,
        block_wait: Some(wait),
        more_sessions: true,
        receive_buffers: Some(RECEIVE_BUFFERS),
        guard: GuardLimits {
            silence: Some(SILENCE),
            stall: STALL,
            unacknowledged: UNACKNOWLEDGED,
        },
        ..TransportTuning::default()
    }
}

#[cfg(test)]
mod tests {
    use super::super::core::DEFAULT_MAX_MESSAGE_BYTES;
    use super::*;

    #[test]
    fn a_clients_link_waits_for_its_largest_request_at_the_floor_rate_up_to_a_cap() {
        let default = request_wait(DEFAULT_MAX_MESSAGE_BYTES);
        assert!(default >= Duration::from_secs(69), "{default:?}");
        assert!(default < Duration::from_secs(70), "{default:?}");
        assert_eq!(request_wait(0), BLOCK_MARGIN);
        assert_eq!(request_wait(u32::MAX), MAX_BLOCK_WAIT);
    }

    #[test]
    fn motion_holds_a_connection_for_as_long_as_a_request_may_take_not_a_part() {
        let hold = Duration::from_nanos(hold_ns(DEFAULT_MAX_MESSAGE_BYTES));
        assert_eq!(hold, request_wait(DEFAULT_MAX_MESSAGE_BYTES));
        assert!(hold > PART_WAIT);
    }

    #[test]
    fn a_robot_sessions_links_keep_their_own_limits() {
        let robot = TransportTuning::default();
        assert_eq!(robot.lease, Duration::from_secs(1));
        assert_eq!(robot.block_wait, None);
        assert_eq!(robot.guard.silence, None);
        assert_eq!(robot.guard.stall, Duration::from_millis(2500));
        assert_eq!(robot.guard.unacknowledged, Duration::from_secs(2));
    }
}
