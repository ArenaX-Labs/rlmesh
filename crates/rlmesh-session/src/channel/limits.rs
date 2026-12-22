//! How long a pair waits before it gives up on a link: every limit, what it is for, and what
//! breaks when it is lower.
//!
//! One rule decides that a link is dead: a peer is alive as long as it sends. A live peer sends
//! at least a keep-alive every [`LEASE`] / [`KEEP_ALIVES`], so a server cuts a link that brought
//! nothing for [`SILENCE`], and Zenoh ends one on either side after [`LEASE`]. The idle timeout
//! ([`DEFAULT_IDLE_TIMEOUT_MS`](super::core::DEFAULT_IDLE_TIMEOUT_MS)) is another matter: it
//! ends a connection whose link lives and whose application does not.

use std::time::Duration;

use crate::crypto::sealed::OVERHEAD;
use crate::transport::{GuardLimits, TransportTuning};

/// How long Zenoh keeps a link that brings nothing: it notices a peer that vanished without
/// closing. Lower, a short gap or a few lost packets end a healthy run: TCP sends again after
/// 0.2, 0.6, 1.4, 3 and 6.2 s, so a gap of 5 s is over for Zenoh only after 6.2 s.
pub(super) const LEASE: Duration = Duration::from_secs(12);

/// Keep-alives in one [`LEASE`], one every 3 s. Fewer, and a single late one looks like silence.
pub(super) const KEEP_ALIVES: u32 = 4;

/// How long a server's guard lets a link bring nothing before it resets its socket. It comes
/// before [`LEASE`], because a send still waiting on a link blocks Zenoh's close of it, and with
/// it every link of the process, for up to [`block_wait`]; a reset socket ends that send first.
/// Lower, it ends the runs a lower [`LEASE`] would.
pub(super) const SILENCE: Duration = Duration::from_secs(10);

/// How long a peer that sends only keep-alives may take nothing sent to it: it no longer reads,
/// and every send to it waits. Lower, it cuts a healthy peer whose acknowledgements wait behind
/// its own large request on a slow link.
pub(super) const STALL: Duration = Duration::from_secs(10);

/// How long the kernel itself keeps sent bytes unacknowledged on a server's links, a backstop
/// for the guard on Linux. Lower, it cuts the healthy peers [`STALL`] spares, since the kernel
/// does not count what they send.
pub(super) const UNACKNOWLEDGED: Duration = Duration::from_secs(30);

/// The slowest link, in bytes a second, over which a pair's largest message is pushed before
/// Zenoh gives up on the link.
const FLOOR_RATE: u64 = 1 << 20;
/// Zenoh's own wait for one blocking message, kept as a margin on top of the transfer.
const BLOCK_MARGIN: Duration = Duration::from_secs(5);
/// The longest a pair's link waits on one message, whatever its limit.
const MAX_BLOCK_WAIT: Duration = Duration::from_secs(600);

/// The receive buffers a pair's link keeps for reuse, a camera frame's worth. Lower, a larger
/// message allocates and zeroes the rest each time.
const RECEIVE_BUFFERS: usize = 1 << 20;

/// How long a pair's link lets one message of `limit` bytes take to be pushed: the transfer at
/// [`FLOOR_RATE`] and a margin, at most [`MAX_BLOCK_WAIT`]. Zenoh counts it over the whole
/// message, so lower, a large message on a slow link never arrives.
pub(super) fn block_wait(limit: u32) -> Duration {
    let sealed = u64::from(limit) + OVERHEAD as u64;
    let transfer = Duration::from_millis(sealed.saturating_mul(1000) / FLOOR_RATE);
    (BLOCK_MARGIN + transfer).min(MAX_BLOCK_WAIT)
}

/// How long past a peer's last authenticated message its link moving bytes still counts as the
/// peer heard: the time its link lets one message of `limit` bytes take to be pushed. Lower, a
/// large message that holds back the keep-alives behind it ends a healthy connection.
pub(super) fn hold_ns(limit: u32) -> u64 {
    u64::try_from(block_wait(limit).as_nanos()).unwrap_or(u64::MAX)
}

/// The link settings both ends share, for messages of up to `limit` bytes.
pub(super) fn tuning(limit: u32) -> TransportTuning {
    TransportTuning {
        lease: LEASE,
        keep_alive: KEEP_ALIVES,
        block_wait: Some(block_wait(limit)),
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
    fn a_pairs_link_waits_for_its_largest_message_at_the_floor_rate_up_to_a_cap() {
        let default = block_wait(DEFAULT_MAX_MESSAGE_BYTES);
        assert!(default >= Duration::from_secs(69), "{default:?}");
        assert!(default < Duration::from_secs(70), "{default:?}");
        assert_eq!(block_wait(0), BLOCK_MARGIN);
        assert_eq!(block_wait(u32::MAX), MAX_BLOCK_WAIT);
    }

    #[test]
    fn the_guard_acts_before_zenoh_and_no_single_late_keep_alive_is_silence() {
        assert!(SILENCE + crate::transport::GUARD_SCAN * 2 < LEASE);
        assert!(LEASE / KEEP_ALIVES * 2 < SILENCE);
        assert!(UNACKNOWLEDGED > LEASE);
    }

    /// TCP doubles its wait from 200 ms with each retry, so a gap is over for the peer at the
    /// first retry after it.
    #[test]
    fn a_gap_of_five_seconds_is_over_before_the_guard_acts_on_it() {
        let gap = Duration::from_secs(5);
        let mut wait = Duration::from_millis(200);
        let mut retry = wait;
        while retry < gap {
            wait *= 2;
            retry += wait;
        }
        assert!(
            retry < SILENCE,
            "the first retry after it comes at {retry:?}"
        );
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
