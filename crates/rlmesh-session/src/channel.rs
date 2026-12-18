//! The pair channel on Zenoh: an evaluation's two-party session between a server (an env or a
//! model) and its client (the driver), over one link.
//!
//! The protocol is [`core`] (`rlmesh_protocol::channel`), sans-IO; this module is its network
//! end. A server declares exactly two queryables, `hs` and its request key (`l/{name}` for an
//! env, `m/{name}` for a model), and nothing else on the wire: no liveliness token, no
//! subscription, no publication. A client opens one Zenoh link, runs the handshake and the
//! hello, and then sends only what it is asked to, plus a keep-alive after a quarter of the idle
//! timeout with nothing else sent.
//!
//! - [`Serving`]: a server, from a [`Transport`] ([`Serving::start`]) or listening at an
//!   address of its own ([`listen`]). Its operations run in a [`Handler`].
//! - [`Connection`]: a client's connection ([`connect`], [`Connection::open`]): requests,
//!   their answers ([`Replies`]), cancel and close.
//!
//! An address is a participant address (`host:port[/session]/name`, keyed as a server's invite
//! prints it, `host:port/session#key/name`): the same grammar, key and
//! link gate as a session host's ([`crate::address`]). A server admits the clients the key
//! admits: the `local` device of the key, as a session host does, and the keys its
//! [`ListenOptions::admit`] adds.
//!
//! Control messages (the handshake, hello, keep-alive, cancel, close, and their replies) travel
//! at [`CONTROL_PRIORITY`], calls and their answers at [`CALL_PRIORITY`]. A reply travels at its
//! query's priority (Zenoh sets no other), so a working notice or a refusal of a call goes at the
//! call's.
//!
//! A server learns that a client's link closed from Zenoh's own transport events and ends that
//! connection at once ([`core::ChannelServer::peer_lost`]); a client learns that its server went
//! away when a query's replies end without its last.
//!
//! [`Transport`]: crate::transport::Transport

use std::time::Duration;

use zenoh::qos::Priority;

use crate::error::SessionError;
use crate::wire::CtlError;

pub use rlmesh_protocol::channel as core;

mod client;
mod listen;
mod server;

pub use client::{Connection, DialOptions, Replies};
pub use listen::{ListenOptions, connect, listen};
pub use server::{Answers, Call, FnHandler, Handler, Serving, ServingStats, handler_fn};

/// The Zenoh priority of control messages and their replies.
pub const CONTROL_PRIORITY: Priority = Priority::RealTime;
/// The Zenoh priority of calls and their answers: below control, so a keep-alive or a cancel
/// passes a large answer's fragments on the one link.
pub const CALL_PRIORITY: Priority = Priority::InteractiveHigh;

/// Why a pair channel could not connect, serve or answer.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The address, the credential, the link or Zenoh.
    #[error(transparent)]
    Session(#[from] SessionError),
    /// The handshake or a check of the server's accept failed, or a reply was malformed.
    #[error(transparent)]
    Channel(#[from] core::ChannelError),
    /// The server serves another client (`BUSY`): dial again later.
    #[error("the server is busy: {}", .0.message)]
    Busy(CtlError),
    /// The server refused the request.
    #[error("request {request_id} was refused: {refusal}")]
    Refused {
        /// The request.
        request_id: u64,
        /// What the server said.
        refusal: CtlError,
    },
    /// The server holds as many of this connection's calls as it runs at once.
    #[error("request {request_id} was refused: the server is at its limit of calls in flight ({})", .refusal.message)]
    Overloaded {
        /// The request.
        request_id: u64,
        /// What the server said.
        refusal: CtlError,
    },
    /// What answered at the address is not a pair server.
    #[error("{0}")]
    NotChannel(String),
    /// No server answered the handshake in time.
    #[error("no pair server answered at {what} within {waited:?}")]
    NoServer {
        /// What was dialled.
        what: String,
        /// How long it waited.
        waited: Duration,
    },
    /// The request's replies ended without its last one, every time it was sent.
    #[error(
        "request {request_id}: the server ended it without an answer {attempts} times: it went \
         away or ended this connection"
    )]
    Gone {
        /// The request.
        request_id: u64,
        /// How often it was sent.
        attempts: u32,
    },
    /// No answer and no working notice for the idle timeout.
    #[error(
        "request {request_id}: no answer and no working notice from the server for the idle \
         timeout ({idle:?}): the server is stuck or unreachable"
    )]
    Silent {
        /// The request.
        request_id: u64,
        /// The connection's idle timeout.
        idle: Duration,
    },
    /// The request was cancelled.
    #[error("request {0} was cancelled")]
    Cancelled(u64),
    /// The request is over the connection's size limit; nothing was sent.
    #[error("the request is {len} bytes sealed, over the server's limit of {limit}")]
    TooLarge {
        /// The sealed request's size.
        len: usize,
        /// The limit, sealed.
        limit: usize,
    },
    /// The connection is closed.
    #[error("the connection is closed")]
    Closed,
}

impl Error {
    pub(crate) fn refused(request_id: u64, refusal: CtlError) -> Self {
        if refusal.status == crate::wire::CtlStatus::Busy {
            Self::Overloaded {
                request_id,
                refusal,
            }
        } else {
            Self::Refused {
                request_id,
                refusal,
            }
        }
    }
}

/// A monotonic clock in nanoseconds since its creation, and the tokio instant of a reading.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Clock {
    start: tokio::time::Instant,
}

impl Clock {
    pub(crate) fn new() -> Self {
        Self {
            start: tokio::time::Instant::now(),
        }
    }

    pub(crate) fn now_ns(&self) -> u64 {
        u64::try_from(self.start.elapsed().as_nanos()).unwrap_or(u64::MAX)
    }

    pub(crate) fn instant(&self, ns: u64) -> tokio::time::Instant {
        self.start + Duration::from_nanos(ns)
    }
}

/// Far beyond any call: the core's idle timeout, not Zenoh's, ends a silent request.
pub(crate) const QUERY_TIMEOUT: Duration = Duration::from_secs(7 * 24 * 3600);

/// A message at least this large is sealed or opened on a blocking thread.
const BULK_INLINE: usize = 256 << 10;

/// Runs `work`, a pass over a message of `len` bytes, off the async workers when it is large.
/// Never under the core's lock.
pub(crate) async fn bulk<T: Send + 'static>(
    len: usize,
    work: impl FnOnce() -> T + Send + 'static,
) -> T {
    if len < BULK_INLINE {
        return work();
    }
    match tokio::task::spawn_blocking(work).await {
        Ok(done) => done,
        Err(err) => std::panic::resume_unwind(err.into_panic()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::CtlStatus;

    #[test]
    fn a_busy_call_is_an_overload_and_any_other_refusal_a_refusal() {
        let busy = Error::refused(3, CtlError::new(CtlStatus::Busy, "full"));
        assert!(
            matches!(busy, Error::Overloaded { request_id: 3, .. }),
            "{busy:?}"
        );
        let stale = Error::refused(4, CtlError::new(CtlStatus::Expired, "old"));
        assert!(
            matches!(stale, Error::Refused { request_id: 4, .. }),
            "{stale:?}"
        );
    }

    #[tokio::test]
    async fn the_clock_maps_its_readings_back_to_instants() {
        let clock = Clock::new();
        let now = clock.now_ns();
        let at = clock.instant(now);
        let back = at.duration_since(clock.instant(0));
        assert_eq!(u64::try_from(back.as_nanos()).expect("small"), now);
    }
}
