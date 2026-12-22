//! The pair channel: an evaluation's two-party session between a **server** (an env or a
//! model) and its **client** (the driver), as sans-IO state machines.
//!
//! It is the bottom layer of the session, not a second protocol: the same key namespace, the
//! same Noise IK handshake ([`crate::crypto::handshake`], under [`pair_prologue`]), the same
//! `Sealed` envelope and replay windows. It has no host, roster, leases, issued keys,
//! heartbeats or clock exchange, and nothing in it sends unless asked, except a client's
//! keep-alive and a server's working notices.
//!
//! - Join: one handshake on `hs` ([`ClientHandshake`], [`ChannelServer::handshake`]), under a
//!   crypto suite ([`crate::crypto::suite`]): the client chooses one from its allow-list and
//!   sends both, the prologue binds both, and the server accepts only the best suite of the
//!   offer that its own allow-list holds. The accept states the profile, the server kind, the
//!   connection's generation, its key ids, payload level, limits, features and the server's
//!   suites; the client checks each.
//! - Confirm: a connection takes effect when its first sealed request, a hello, authenticates
//!   under its up key. A replayed msg 1 makes a candidate nobody can confirm.
//! - Requests: one sealed request path on the server's request key (`l/{name}` or
//!   `m/{name}`). A request may have several replies; the server keeps the replies of its last
//!   completed requests, so a retry under the same request id gets the first result and never
//!   runs the operation twice.
//! - Parts: an answer over [`PART_BYTES`] goes as several replies, which the client joins
//!   ([`Joined`]). Requests go whole. A server drops the parts it has not sent of an answer
//!   whose request was cancelled or whose connection ended ([`Outgoing::is_wanted`]).
//! - Liveness: an idle timeout from the last authenticated message, a client keep-alive after a
//!   quarter of it, working notices from the server on a slow request, an explicit close, and
//!   the transport's own report of a lost peer.
//!
//! Every time is a caller's monotonic nanosecond count (`now_ns`); nothing here reads a clock,
//! draws randomness of its own or does I/O.
//!
//! [`pair_prologue`]: crate::crypto::handshake::pair_prologue

use crate::crypto::handshake::{self, HandshakeError};
use crate::crypto::lp::LpTooLong;
use crate::crypto::sealed::{OVERHEAD, Sealing};
use crate::crypto::{Kind, OpenError, SealError, Security};
use crate::prelude::*;
use crate::segments::{SegmentBuf, Segments};
use crate::wire::CtlError;
use crate::wire::channel::{ChannelLimits, ChannelOp, ChannelRequest, Operation, ServerKind};
use crate::wire::codec;
use crate::wire::error::WireError;
use crate::wire::ids::{ParticipantId, SessionId, TenantId};
use crate::wire::keys::SessionKeys;
use alloc::sync::{Arc, Weak};
use bytes::{BufMut, Bytes};

mod client;
mod parts;
mod server;
mod window;

pub use client::{
    ChannelClient, ClientConfig, ClientHandshake, Expired, InboundReply, Incoming, Outbound, Poll,
    Prepared,
};
pub use parts::Joined;
pub use server::{
    ChannelServer, Clients, EndReason, HandshakeAnswer, Inbound, MAX_FEATURE_BYTES, MAX_FEATURES,
    Policy, QueryId, ServerConfig, ServerCounters, ServerEvent,
};

/// How many handshakes an exclusive server holds unconfirmed at once; the oldest goes first.
pub const DEFAULT_CANDIDATES: usize = 8;
/// The most unconfirmed handshakes a shared server holds by default, however many connections
/// it may hold.
pub const MAX_CANDIDATES: usize = 4096;
/// Candidates dropped at the bound whose hellos a server answers with the hint to redial, the
/// newest kept.
const EVICTED_REMEMBERED: usize = 1024;
/// The largest clear hint a client reads.
const MAX_HINT_BYTES: usize = 1024;
/// How long a server holds an unconfirmed handshake.
pub const DEFAULT_HANDSHAKE_TIMEOUT_NS: u64 = 10_000_000_000;
/// A connection with no authenticated message for this long is closed.
pub const DEFAULT_IDLE_TIMEOUT_MS: u32 = 30_000;
/// The shortest idle timeout a server states and a client accepts.
pub const MIN_IDLE_TIMEOUT_MS: u32 = 5_000;
/// Completed requests whose replies a server keeps per connection.
pub const DEFAULT_REPLY_WINDOW: u32 = 8;
/// The bytes of replies a server keeps per connection; the oldest request's go first.
pub const DEFAULT_REPLY_WINDOW_BYTES: usize = 64 << 20;
/// The most bytes of an answer a server sends in one reply: a larger answer goes in parts of this
/// size, and a client takes parts of any size.
///
/// A server's link gives a message 5 s to be pushed, so this size sets the slowest link that
/// large answers cross: about 0.2 MB/s, or 2 Mbit/s. Twice the size needs a link twice as fast,
/// and a slower one ends the run. Half of it would cut a 640x480 image, which goes whole here.
pub const PART_BYTES: usize = 1 << 20;
/// The largest answer a client joins from parts.
pub const MAX_ANSWER_BYTES: usize = 1 << 30;
/// The most calls a server runs at once on one connection.
pub const DEFAULT_MAX_IN_FLIGHT: u32 = 256;
/// The largest request a server takes.
pub const DEFAULT_MAX_MESSAGE_BYTES: u32 = 64 << 20;
/// The largest `HandshakeRequest` a server reads: room for a later suite's msg 1, so a build
/// that lacks the suite still reads the request and refuses it readably.
pub const MAX_HANDSHAKE_REQUEST_BYTES: usize = 16 << 10;
/// The largest `HandshakeReply` a client reads: the largest Noise message and its framing.
pub const MAX_HANDSHAKE_REPLY_BYTES: usize = 65_535 + 1_024;
/// The most live connections a shared server holds.
pub const DEFAULT_MAX_SHARED: usize = 64;
/// The payload level a server offers and a client requires by default: integrity only, as the
/// session's lockstep path.
pub const DEFAULT_SECURITY: Security = Security::Mac;

/// The clear answer to a hello under a handshake `server` no longer holds: an encoded
/// `HandshakeReply` refusal, `EXPIRED`.
fn retry_hint(server: &ParticipantId) -> Vec<u8> {
    codec::encode_handshake_reply(&Err(CtlError::new(
        crate::wire::CtlStatus::Expired,
        format!("server {server} dropped this handshake for newer ones; dial again"),
    )))
}

/// Reads a reply to a hello that did not open as the server's clear hint that it dropped the
/// handshake the hello confirms. It is unauthenticated: a reason to dial again within the
/// dial's deadline, and nothing more.
pub fn read_retry_hint(msg: &[u8]) -> Option<CtlError> {
    if msg.len() > MAX_HINT_BYTES {
        return None;
    }
    match codec::decode_handshake_reply(msg) {
        Ok(Err(refusal)) if refusal.status == crate::wire::CtlStatus::Expired => Some(refusal),
        _ => None,
    }
}

/// How strongly one answer to a pair handshake, on the shared `hs`, speaks for the server the
/// handshake named: 0 for msg 2, 1 for a refusal over suites that names the server's suites,
/// 2 for any other refusal but `UNAUTHENTICATED`, 3 for `UNAUTHENTICATED` (what a server that is
/// not the named one, or a robot session's host, answers), `None` for bytes that are not a reply
/// or are over [`MAX_HANDSHAKE_REPLY_BYTES`]. A client keeps the lowest, the first among equals.
/// Every refusal is unauthenticated: the rank picks the error to report and the one redial, and
/// nothing else.
pub fn handshake_reply_rank(reply: &[u8]) -> Option<u8> {
    if reply.len() > MAX_HANDSHAKE_REPLY_BYTES {
        return None;
    }
    match codec::decode_handshake_reply(reply).ok()? {
        Ok(_) => Some(0),
        Err(refusal) => Some(match refusal.status {
            crate::wire::CtlStatus::Incompatible
                if !codec::decode_handshake_reply_suites(reply).is_empty() =>
            {
                1
            }
            crate::wire::CtlStatus::Unauthenticated => 3,
            _ => 2,
        }),
    }
}

/// The limits a server states by default.
pub const DEFAULT_LIMITS: ChannelLimits = ChannelLimits {
    max_message_bytes: DEFAULT_MAX_MESSAGE_BYTES,
    idle_timeout_ms: DEFAULT_IDLE_TIMEOUT_MS,
    reply_window: DEFAULT_REPLY_WINDOW,
    max_in_flight: DEFAULT_MAX_IN_FLIGHT,
};

/// The most bytes a request's id takes in its message: a field tag and the widest varint.
const WIDEST_ID: usize = 11;

/// The bytes a call of `operation` counts against its connection's
/// [`max_message_bytes`](ChannelLimits::max_message_bytes): its request's encoded length, with
/// the request's id counted at its widest, so the count is the same whenever the call is sent.
/// A client refuses a call over the limit before sending it, and a server, which counts the
/// bytes it receives, never refuses one the count admits.
pub fn call_len(operation: &Operation) -> usize {
    let request = ChannelRequest::new(1, ChannelOp::Call(operation.clone()));
    counted_len(
        Plain::new(codec::ChannelMessage::request(&request)).len(),
        1,
    )
}

/// [`call_len`] of a request whose message is `encoded_len` bytes with the id `request_id`,
/// from 1.
pub(crate) fn counted_len(encoded_len: usize, request_id: u64) -> usize {
    encoded_len - 1 - prost::encoding::encoded_len_varint(request_id) + WIDEST_ID
}

/// Why a pair client could not join, send or open.
#[derive(Debug, thiserror::Error)]
pub enum ChannelError {
    /// The handshake failed: msg 2 did not authenticate, or the caller's RNG failed.
    #[error(transparent)]
    Handshake(#[from] HandshakeError),
    /// A name is over 65,535 bytes.
    #[error(transparent)]
    TooLong(#[from] LpTooLong),
    /// The server refused. At the handshake this is an unauthenticated hint; after it, the
    /// server's sealed answer.
    #[error("refused: {0}")]
    Refused(CtlError),
    /// The server's accept fails this client's checks: another profile, revision or server
    /// kind, a level under its minimum, or a feature it lacks.
    #[error("incompatible: {0}")]
    Incompatible(String),
    /// It authenticated but did not decode.
    #[error(transparent)]
    Wire(#[from] WireError),
    /// Sealing failed.
    #[error(transparent)]
    Seal(#[from] SealError),
    /// A message under the down key failed to open: forged, replayed or another connection's.
    #[error(transparent)]
    Open(#[from] OpenError),
    /// A request before the server welcomed the connection, or a second hello.
    #[error("the connection is not open")]
    NotOpen,
    /// The connection was closed.
    #[error("the connection is closed")]
    Closed,
    /// An operation another kind of server runs.
    #[error("{0} does not run this operation")]
    WrongServer(ServerKind),
    /// No request with this id is in flight.
    #[error("no request {0} is in flight")]
    UnknownRequest(u64),
    /// The request passed the caller's deadline and was cancelled.
    #[error("request {request_id} passed its deadline of {after:?} and was cancelled")]
    TimedOut {
        /// The request.
        request_id: u64,
        /// The deadline, from when the request was made.
        after: core::time::Duration,
    },
    /// An answer, or a part of one, skipped one: the replies of request `request_id` from index
    /// `expected` on were lost.
    #[error("request {request_id} skipped from answer {expected} to {got}")]
    Gap {
        /// The request.
        request_id: u64,
        /// The answer expected next.
        expected: u32,
        /// The answer received.
        got: u32,
    },
}

/// Where a pair channel lives: the tenant and session namespace and the server's name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Address {
    /// The tenant.
    pub tenant: TenantId,
    /// The session.
    pub session: SessionId,
    /// The server's name: its request key's last chunk.
    pub server: ParticipantId,
    /// What the server serves.
    pub kind: ServerKind,
}

impl Address {
    /// The handshake key (`hs`).
    pub fn handshake_key(&self) -> String {
        SessionKeys::new(&self.tenant, self.session).handshake()
    }

    /// The server's one request key: `l/{name}` for an env, `m/{name}` for a model.
    pub fn request_key(&self) -> String {
        let keys = SessionKeys::new(&self.tenant, self.session);
        match self.kind {
            ServerKind::Env => keys.lockstep(&self.server),
            ServerKind::Model => keys.model(&self.server),
        }
    }

    pub(crate) fn prologue(
        &self,
        client: &ParticipantId,
        suite: u32,
        offer: &[u32],
    ) -> Result<Vec<u8>, LpTooLong> {
        handshake::pair_prologue(
            self.tenant.as_str(),
            &self.session.to_string(),
            self.server.as_str(),
            client.as_str(),
            suite,
            offer,
        )
    }
}

/// A received message held in the buffers it arrived in
/// ([`ChannelClient::inbound_received`], [`ChannelServer::inbound_received`]).
pub trait Received: Send + 'static {
    /// Calls `with` once with its bytes, in order.
    fn with_segments(&self, with: &mut dyn FnMut(&[&[u8]]));

    /// Its bytes, in order, buffer by buffer.
    fn segments(&self) -> Vec<&[u8]>;
}

impl Received for Vec<u8> {
    fn with_segments(&self, with: &mut dyn FnMut(&[&[u8]])) {
        with(&[self]);
    }

    fn segments(&self) -> Vec<&[u8]> {
        vec![self]
    }
}

impl Received for Vec<Bytes> {
    fn with_segments(&self, with: &mut dyn FnMut(&[&[u8]])) {
        with(&self.segments());
    }

    fn segments(&self) -> Vec<&[u8]> {
        self.iter().map(Bytes::as_ref).collect()
    }
}

/// Reads `msg` through `f`: `None` if it never handed over its bytes.
pub(crate) fn read<R>(msg: &dyn Received, f: impl FnOnce(&SegmentBuf<'_>) -> R) -> Option<R> {
    let mut f = Some(f);
    let mut out = None;
    msg.with_segments(&mut |segments| {
        if let Some(f) = f.take() {
            out = Some(f(&SegmentBuf::new(segments)));
        }
    });
    out
}

/// A message to seal: a small one encoded once, a larger one in its wire form, whose large
/// slabs stay shared with whoever built it and which is encoded straight into each seal. Keeping
/// or resending it copies no large slab.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Plain {
    body: PlainBody,
    len: usize,
}

#[derive(Clone, Debug, PartialEq)]
enum PlainBody {
    Encoded(Bytes),
    Message(codec::ChannelMessage),
    Segments(Arc<[Bytes]>),
}

impl Plain {
    /// An encoded message in the buffers it lies in.
    fn segments(segments: Vec<Bytes>) -> Self {
        Self {
            len: segments.iter().map(Bytes::len).sum(),
            body: PlainBody::Segments(segments.into()),
        }
    }

    pub(crate) fn new(wire: codec::ChannelWire) -> Self {
        match wire {
            codec::ChannelWire::Encoded(bytes) => Self {
                len: bytes.len(),
                body: PlainBody::Encoded(Bytes::from(bytes)),
            },
            codec::ChannelWire::Message(message) => Self {
                len: message.encoded_len(),
                body: PlainBody::Message(message),
            },
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    fn write(&self, out: &mut Segments) {
        match &self.body {
            PlainBody::Encoded(bytes) => out.put(bytes.clone()),
            PlainBody::Message(message) => message.encode_into(out),
            PlainBody::Segments(segments) => {
                segments.iter().for_each(|segment| out.put(segment.clone()));
            }
        }
    }
}

/// A message whose sequence number is taken but which is not sealed yet: seal it outside the
/// lock its server or client is held under, so a large body holds up no other message. Sealing
/// it again gives the same bytes.
pub struct Outgoing {
    sealing: Sealing,
    keyexpr: Arc<str>,
    plain: Plain,
    wanted: Option<Weak<()>>,
}

impl Outgoing {
    pub(crate) fn new(sealing: Sealing, keyexpr: &Arc<str>, plain: Plain) -> Self {
        Self {
            sealing,
            keyexpr: keyexpr.clone(),
            plain,
            wanted: None,
        }
    }

    /// Whether it is still worth sending: false for a part of an answer whose request was
    /// cancelled or whose connection ended.
    pub fn is_wanted(&self) -> bool {
        self.wanted.as_ref().is_none_or(|w| w.strong_count() > 0)
    }

    /// Its kind: each kind has its own sequence numbers and replay window.
    pub fn kind(&self) -> Kind {
        self.sealing.header().kind
    }

    /// The key it is sealed under, which names its connection.
    pub fn key_id(&self) -> u32 {
        self.sealing.header().key_id
    }

    /// The sealed message's length in bytes.
    pub fn sealed_len(&self) -> usize {
        OVERHEAD + self.plain.len()
    }

    /// Seals it into one buffer.
    ///
    /// # Errors
    /// [`SealError`] for a body too long to seal.
    pub fn seal(&self) -> Result<Vec<u8>, SealError> {
        Ok(self.seal_segments()?.concat())
    }

    /// Seals it into the buffers it lies in: an integrity-only body, and each large slab in it,
    /// is not copied.
    ///
    /// # Errors
    /// [`SealError`] for a body too long to seal.
    pub fn seal_segments(&self) -> Result<Vec<Bytes>, SealError> {
        self.sealing
            .duplicate()
            .finish_segments(&self.keyexpr, |out| self.plain.write(out))
    }
}

impl Clone for Outgoing {
    fn clone(&self) -> Self {
        Self {
            sealing: self.sealing.duplicate(),
            keyexpr: self.keyexpr.clone(),
            plain: self.plain.clone(),
            wanted: self.wanted.clone(),
        }
    }
}

impl PartialEq for Outgoing {
    fn eq(&self, other: &Self) -> bool {
        self.sealing.header() == other.sealing.header()
            && self.keyexpr == other.keyexpr
            && self.plain == other.plain
    }
}

impl core::fmt::Debug for Outgoing {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Outgoing")
            .field("header", self.sealing.header())
            .field("keyexpr", &self.keyexpr)
            .field("len", &self.plain.len())
            .finish()
    }
}

pub(crate) fn request_kind(call: bool) -> Kind {
    if call {
        Kind::ChannelRequest
    } else {
        Kind::ChannelControl
    }
}

pub(crate) fn reply_kind(answer: bool) -> Kind {
    if answer {
        Kind::ChannelReply
    } else {
        Kind::ChannelNotice
    }
}

pub(crate) fn level_name(security: Security) -> &'static str {
    match security {
        Security::Mac => "MAC (integrity only)",
        Security::Seal => "SEAL (encrypted)",
    }
}

pub(crate) fn at_least(security: Security, minimum: Security) -> bool {
    security == Security::Seal || minimum == Security::Mac
}

#[cfg(test)]
mod tests;
