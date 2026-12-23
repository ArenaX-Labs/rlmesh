//! The pair channel: one server (an env or a model) and its client, on the session's keys,
//! handshake and envelope. Nothing sends unless asked, except a client's keep-alive and a server's
//! working notices.
//!
//! A connection takes effect when its first sealed request authenticates, so a replayed msg 1 makes
//! a candidate nobody can confirm. A retry under the same request id gets the first result and
//! never runs the operation twice.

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
    ChannelServer, Clients, EndReason, HandshakeAnswer, Inbound, Policy, QueryId, ServerConfig,
    ServerCounters, ServerEvent,
};

pub const DEFAULT_CANDIDATES: usize = 8;
pub const MAX_CANDIDATES: usize = 4096;
/// A hello under one of these gets the hint to redial.
const EVICTED_REMEMBERED: usize = 1024;
const MAX_HINT_BYTES: usize = 1024;
pub const DEFAULT_HANDSHAKE_TIMEOUT_NS: u64 = 10_000_000_000;
pub const DEFAULT_IDLE_TIMEOUT_MS: u32 = 30_000;
/// What an env or model server states at the least, and its client accepts.
pub const MIN_IDLE_TIMEOUT_MS: u32 = 5_000;
pub const DEFAULT_REPLY_WINDOW: u32 = 8;
/// The oldest request's go first.
pub const DEFAULT_REPLY_WINDOW_BYTES: usize = 64 << 20;
/// An answer in parts needs a connection that really gets 2 Mbit/s, and one with parts of twice the
/// size twice that. A 640x480 image still goes whole.
pub const PART_BYTES: usize = 1 << 20;
pub const MAX_ANSWER_BYTES: usize = 1 << 30;
pub const DEFAULT_MAX_IN_FLIGHT: u32 = 256;
pub const DEFAULT_MAX_MESSAGE_BYTES: u32 = 64 << 20;
/// Room for a later suite's msg 1, so a build that lacks the suite refuses it readably.
pub const MAX_HANDSHAKE_REQUEST_BYTES: usize = 16 << 10;
/// The largest Noise message and its framing.
pub const MAX_HANDSHAKE_REPLY_BYTES: usize = 65_535 + 1_024;
pub const DEFAULT_MAX_SHARED: usize = 64;
pub const DEFAULT_SECURITY: Security = Security::Mac;

fn retry_hint(server: &ParticipantId) -> Vec<u8> {
    codec::encode_handshake_reply(&Err(CtlError::new(
        crate::wire::CtlStatus::Expired,
        format!("server {server} dropped this handshake for newer ones; dial again"),
    )))
}

/// Unauthenticated: a reason to dial again within the dial's deadline, and nothing more.
pub fn read_retry_hint(msg: &[u8]) -> Option<CtlError> {
    if msg.len() > MAX_HINT_BYTES {
        return None;
    }
    match codec::decode_handshake_reply(msg) {
        Ok(Err(refusal)) if refusal.status == crate::wire::CtlStatus::Expired => Some(refusal),
        _ => None,
    }
}

/// The lowest wins, the first among equals: msg 2, a refusal naming suites, any other,
/// `UNAUTHENTICATED`. Refusals are unauthenticated: the rank picks the error to report and the one
/// redial, and nothing else.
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

pub const DEFAULT_LIMITS: ChannelLimits = ChannelLimits {
    max_message_bytes: DEFAULT_MAX_MESSAGE_BYTES,
    idle_timeout_ms: DEFAULT_IDLE_TIMEOUT_MS,
    reply_window: DEFAULT_REPLY_WINDOW,
    max_in_flight: DEFAULT_MAX_IN_FLIGHT,
};

/// A field tag and the widest varint.
const WIDEST_ID: usize = 11;

/// The id counts at its widest, so the length is the same whenever the call is sent and a server
/// never refuses a call its client let through.
pub fn call_len(operation: &Operation) -> usize {
    let request = ChannelRequest::new(1, ChannelOp::Call(operation.clone()));
    counted_len(
        PlainMessage::new(codec::ChannelMessage::request(&request)).len(),
        1,
    )
}

pub(crate) fn counted_len(encoded_len: usize, request_id: u64) -> usize {
    encoded_len - 1 - prost::encoding::encoded_len_varint(request_id) + WIDEST_ID
}

#[derive(Debug, thiserror::Error)]
pub enum ChannelError {
    #[error(transparent)]
    Handshake(#[from] HandshakeError),
    #[error(transparent)]
    TooLong(#[from] LpTooLong),
    /// At the handshake an unauthenticated hint; after it, the server's sealed answer.
    #[error("refused: {0}")]
    Refused(CtlError),
    #[error("incompatible: {0}")]
    Incompatible(String),
    #[error(transparent)]
    Wire(#[from] WireError),
    #[error(transparent)]
    Seal(#[from] SealError),
    #[error(transparent)]
    Open(#[from] OpenError),
    #[error("the connection is not open")]
    NotOpen,
    #[error("the connection is closed")]
    Closed,
    #[error("{0} does not run this operation")]
    WrongServer(ServerKind),
    #[error("no request {0} is in flight")]
    UnknownRequest(u64),
    #[error("request {request_id} passed its deadline of {after:?} and was cancelled")]
    TimedOut {
        request_id: u64,
        after: core::time::Duration,
    },
    #[error("request {request_id} skipped from answer {expected} to {got}")]
    Gap {
        request_id: u64,
        expected: u32,
        got: u32,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Address {
    pub tenant: TenantId,
    pub session: SessionId,
    pub server: ParticipantId,
    pub kind: ServerKind,
}

impl Address {
    pub fn handshake_key(&self) -> String {
        SessionKeys::new(&self.tenant, self.session).handshake()
    }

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

pub trait Received: Send + 'static {
    fn for_each_segment<'a>(&'a self, each: &mut dyn FnMut(&'a [u8]));
}

impl Received for Vec<u8> {
    fn for_each_segment<'a>(&'a self, each: &mut dyn FnMut(&'a [u8])) {
        each(self);
    }
}

impl Received for Vec<Bytes> {
    fn for_each_segment<'a>(&'a self, each: &mut dyn FnMut(&'a [u8])) {
        self.iter().for_each(|segment| each(segment));
    }
}

/// A camera frame's fit.
const STACK_SEGMENTS: usize = 32;

pub(crate) fn read<R>(msg: &dyn Received, f: impl FnOnce(&SegmentBuf<'_>) -> R) -> R {
    let mut stack: [&[u8]; STACK_SEGMENTS] = [&[]; STACK_SEGMENTS];
    let mut heap = Vec::new();
    let mut count = 0;
    msg.for_each_segment(&mut |segment| {
        if let Some(slot) = stack.get_mut(count) {
            *slot = segment;
        } else {
            heap.push(segment);
        }
        count += 1;
    });
    if heap.is_empty() {
        return f(&SegmentBuf::new(&stack[..count]));
    }
    heap.splice(..0, stack);
    f(&SegmentBuf::new(&heap))
}

/// A small message is encoded once; a larger one stays in its wire form, so keeping or resending it
/// copies no large slab.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PlainMessage {
    body: PlainBytes,
    len: usize,
}

#[derive(Clone, Debug, PartialEq)]
enum PlainBytes {
    Encoded(Bytes),
    Message(codec::ChannelMessage),
    Segments(Arc<[Bytes]>),
}

impl PlainMessage {
    fn segments(segments: Vec<Bytes>) -> Self {
        Self {
            len: segments.iter().map(Bytes::len).sum(),
            body: PlainBytes::Segments(segments.into()),
        }
    }

    pub(crate) fn new(wire: codec::ChannelWire) -> Self {
        match wire {
            codec::ChannelWire::Encoded(bytes) => Self {
                len: bytes.len(),
                body: PlainBytes::Encoded(Bytes::from(bytes)),
            },
            codec::ChannelWire::Message(message) => Self {
                len: message.encoded_len(),
                body: PlainBytes::Message(message),
            },
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    fn write(&self, out: &mut Segments) {
        match &self.body {
            PlainBytes::Encoded(bytes) => out.put(bytes.clone()),
            PlainBytes::Message(message) => message.encode_into(out),
            PlainBytes::Segments(segments) => {
                segments.iter().for_each(|segment| out.put(segment.clone()));
            }
        }
    }
}

/// Its sequence number is taken: seal it outside the lock. Sealing it again gives the same bytes.
pub struct Outgoing {
    sealing: Sealing,
    keyexpr: Arc<str>,
    plain: PlainMessage,
    wanted: Option<Weak<()>>,
}

impl Outgoing {
    pub(crate) fn new(sealing: Sealing, keyexpr: &Arc<str>, plain: PlainMessage) -> Self {
        Self {
            sealing,
            keyexpr: keyexpr.clone(),
            plain,
            wanted: None,
        }
    }

    /// False for a part of an answer nobody waits for any more.
    pub fn is_wanted(&self) -> bool {
        self.wanted.as_ref().is_none_or(|w| w.strong_count() > 0)
    }

    pub fn kind(&self) -> Kind {
        self.sealing.header().kind
    }

    pub fn key_id(&self) -> u32 {
        self.sealing.header().key_id
    }

    pub fn sealed_len(&self) -> usize {
        OVERHEAD + self.plain.len()
    }

    pub fn seal(&self) -> Result<Vec<u8>, SealError> {
        Ok(self.seal_segments()?.concat())
    }

    /// Copies neither an integrity-only body nor a large slab.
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
