//! The server's side: handshakes, candidates, live connections and their requests.

use alloc::collections::{BTreeMap, BTreeSet, VecDeque};
use alloc::sync::{Arc, Weak};
use bytes::Bytes;

use super::parts;
use super::window::{ReplyWindow, Stored};
use super::{
    Address, DEFAULT_CANDIDATES, DEFAULT_HANDSHAKE_TIMEOUT_NS, DEFAULT_LIMITS, DEFAULT_MAX_SHARED,
    DEFAULT_REPLY_WINDOW_BYTES, DEFAULT_SECURITY, EVICTED_REMEMBERED, MAX_CANDIDATES,
    MAX_HANDSHAKE_REQUEST_BYTES, MIN_IDLE_TIMEOUT_MS, Outgoing, Plain, Received, read, reply_kind,
    request_kind, retry_hint,
};
use crate::crypto::handshake::IkResponder;
use crate::crypto::replay::ReplayWindow;
use crate::crypto::sealed::{Body, HEADER_LEN, Header, Opening, TAG_LEN};
use crate::crypto::suite::{self, Suite, Suites};
use crate::crypto::{Kind, Rng, SealReceiver, SealSender, Security, StaticKeypair};
use crate::prelude::*;
use crate::wire::channel::{
    Answer, ChannelAccept, ChannelBody, ChannelLimits, ChannelOp, ChannelReply, ChannelRequest,
    Operation, Profile, ServerKind,
};
use crate::wire::codec;
use crate::wire::error::WireError;
use crate::wire::version::{
    PAIR_PARTS, PAIR_REVISION, WIRE_REVISION, missing_features, pair_revision_mismatch,
};
use crate::wire::{CtlError, CtlStatus, Epoch, LeaseToken, LockstepOp, ParticipantId};

/// The transport's handle on one received query, which the server answers through
/// [`ServerEvent::Send`] and ends through `Send { last: true }` or [`ServerEvent::Finish`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct QueryId(pub u64);

/// How many clients a server serves at once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    /// One live connection (an env). The same client's newer connection supersedes it; another
    /// client is refused `BUSY`. A client is a static key and a name: every holder of one
    /// address derives the same key, so the name tells them apart.
    Exclusive,
    /// Up to `max` live connections, each with its own keys (a model).
    Shared {
        /// The most live connections.
        max: usize,
    },
}

impl Policy {
    /// The unconfirmed handshakes a server of this policy holds by default: a few for an
    /// exclusive server, four for each connection a shared one may hold, so every client of a
    /// shared server dialling at once keeps its handshake.
    pub fn candidates(self) -> usize {
        match self {
            Self::Exclusive => DEFAULT_CANDIDATES,
            Self::Shared { max } => max
                .saturating_mul(4)
                .clamp(DEFAULT_CANDIDATES, MAX_CANDIDATES),
        }
    }
}

/// Which clients' static keys a server accepts handshakes from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Clients {
    /// Any key at all. The server's static key is public, so this admits anyone who can reach
    /// the request key: on an exclusive server the first such client holds it `BUSY` for
    /// everyone else, and with the default payload level (`MAC`) anyone on the path can read
    /// calls and answers. Use it only where reaching the server is itself the access control.
    Any,
    /// Only these keys.
    Only(Vec<[u8; 32]>),
}

impl Clients {
    fn admits(&self, key: &[u8; 32]) -> bool {
        match self {
            Self::Any => true,
            Self::Only(keys) => keys.contains(key),
        }
    }
}

/// A pair server's configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServerConfig {
    /// Where it serves.
    pub address: Address,
    /// How many clients it serves at once.
    pub policy: Policy,
    /// Which clients it accepts.
    pub clients: Clients,
    /// The payload level it offers; control messages are always encrypted.
    pub security: Security,
    /// The limits it states. An idle timeout under [`MIN_IDLE_TIMEOUT_MS`] is raised to it.
    pub limits: ChannelLimits,
    /// The bytes of replies it keeps per connection.
    pub reply_window_bytes: usize,
    /// How many unconfirmed handshakes it holds (1 to [`MAX_CANDIDATES`]): when another arrives, the oldest
    /// is dropped, and a hello under it is answered with the clear hint to redial
    /// ([`read_retry_hint`](super::read_retry_hint)).
    pub candidates: usize,
    /// How long it holds an unconfirmed handshake.
    pub handshake_timeout_ns: u64,
    /// Features it implements.
    pub supports: Vec<String>,
    /// Features its clients must implement, by default [`PAIR_PARTS`]: it sends an answer over
    /// [`PART_BYTES`](super::PART_BYTES) in parts to every client.
    pub requires: Vec<String>,
    /// The crypto suites it allows; each handshake reads this list once.
    pub suites: Suites,
    /// Serve even though every allowed suite has a post-quantum key exchange and `security` is
    /// integrity-only, which such a key exchange does not protect ([`ServerConfig::check`]).
    pub post_quantum_integrity: bool,
}

impl ServerConfig {
    /// The defaults for a server at `address` accepting `clients`: exclusive for an env, shared
    /// up to [`DEFAULT_MAX_SHARED`] for a model, holding as many unconfirmed handshakes as its
    /// policy suits ([`Policy::candidates`]).
    pub fn new(address: Address, clients: Clients) -> Self {
        let policy = match address.kind {
            ServerKind::Env => Policy::Exclusive,
            ServerKind::Model => Policy::Shared {
                max: DEFAULT_MAX_SHARED,
            },
        };
        Self {
            address,
            policy,
            clients,
            security: DEFAULT_SECURITY,
            limits: DEFAULT_LIMITS,
            reply_window_bytes: DEFAULT_REPLY_WINDOW_BYTES,
            candidates: policy.candidates(),
            handshake_timeout_ns: DEFAULT_HANDSHAKE_TIMEOUT_NS,
            supports: Vec::new(),
            requires: vec![PAIR_PARTS.to_string()],
            suites: Suites::default(),
            post_quantum_integrity: false,
        }
    }

    /// Whether its suites and payload level may run together: a list whose every suite has a
    /// post-quantum key exchange protects nothing integrity-only payloads carry, so it needs
    /// `post_quantum_integrity`. A server whose configuration fails refuses every handshake.
    ///
    /// # Errors
    /// The reason, for an operator.
    pub fn check(&self) -> Result<(), String> {
        let features = self.supports.len() + self.requires.len();
        if features > MAX_FEATURES {
            return Err(format!(
                "{features} supported and required features; a server states at most {MAX_FEATURES}"
            ));
        }
        if let Some(long) = self
            .supports
            .iter()
            .chain(&self.requires)
            .find(|feature| feature.len() > MAX_FEATURE_BYTES)
        {
            return Err(format!(
                "a feature of {} bytes; each is at most {MAX_FEATURE_BYTES}",
                long.len()
            ));
        }
        suite::check_policy(
            &self.suites,
            self.security == Security::Seal,
            self.post_quantum_integrity,
        )
    }
}

/// The answer to a handshake request: the bytes to reply on `hs`, and what they say.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandshakeAnswer {
    /// The encoded `HandshakeReply`: msg 2, or the refusal.
    pub reply: Vec<u8>,
    /// The candidate's generation, or why it was refused.
    pub result: Result<u32, CtlError>,
}

/// Why a live connection ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EndReason {
    /// The client closed it.
    Closed,
    /// The same client's connection of this generation took over.
    Superseded(u32),
    /// No authenticated message for the idle timeout.
    Idle,
    /// The transport reported the client gone ([`ChannelServer::peer_lost`]).
    PeerLost,
    /// The server sealed the most replies one connection's keys allow; the client reconnects.
    Exhausted,
}

/// What the server asks its caller to do.
#[derive(Clone, Debug, PartialEq)]
pub enum ServerEvent {
    /// A connection is live: its hello authenticated and was welcomed.
    Opened {
        /// Its generation.
        generation: u32,
        /// The client's name.
        client: ParticipantId,
        /// The client's static key.
        key: [u8; 32],
        /// The crypto suite its handshake ran.
        suite: Suite,
        /// Its payload level.
        security: Security,
    },
    /// Run `operation` for request `request_id` of connection `generation`, then answer it
    /// with [`ChannelServer::reply`].
    Run {
        /// The connection.
        generation: u32,
        /// The request.
        request_id: u64,
        /// What to run.
        operation: Operation,
    },
    /// Reply `message` on `query`, in order; when `last`, the query is done.
    Send {
        /// The query.
        query: QueryId,
        /// The reply, to seal outside the server's lock.
        message: Outgoing,
        /// The query's final reply.
        last: bool,
    },
    /// Reply the clear `reply` on `query` and end it: the unauthenticated hint that the
    /// handshake a hello confirms was dropped, so its client redials.
    Hint {
        /// The query.
        query: QueryId,
        /// The encoded hint, sent as it is.
        reply: Vec<u8>,
    },
    /// The query is done with no further reply: drop it.
    Finish {
        /// The query.
        query: QueryId,
    },
    /// Stop running request `request_id` of connection `generation`; a reply to it is ignored.
    Cancel {
        /// The connection.
        generation: u32,
        /// The request.
        request_id: u64,
    },
    /// Connection `generation` ended: stop running `cancelled`, whose queries are finished.
    Ended {
        /// The connection.
        generation: u32,
        /// Why.
        reason: EndReason,
        /// Its requests still running.
        cancelled: Vec<u64>,
    },
}

/// What a server dropped without answering.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ServerCounters {
    /// Sealed messages under a key id no candidate or live connection holds: unknown,
    /// superseded, closed or expired.
    pub unknown_key: u64,
    /// Sealed messages that failed to open: forged, replayed or another key's.
    pub unauthenticated: u64,
    /// Messages that opened but did not decode, came under the wrong kind, or were not a hello
    /// on a candidate.
    pub malformed: u64,
    /// Handshakes refused.
    pub refused_handshakes: u64,
    /// Candidates dropped for a newer one at the bound.
    pub candidates_evicted: u64,
    /// Hellos under a dropped candidate answered with the clear hint to redial.
    pub retry_hints: u64,
    /// Candidates dropped unconfirmed after the handshake timeout.
    pub candidates_expired: u64,
    /// Handshakes refused unrun because they named another server on the shared `hs`.
    pub elsewhere: u64,
}

struct Candidate {
    generation: u32,
    name: ParticipantId,
    key: [u8; 32],
    suite: Suite,
    /// The offer its handshake carried, for an exact replay.
    offer: Vec<u32>,
    /// Its msg 1 and the msg 2 that answered it, for an exact replay.
    msg1: Vec<u8>,
    msg2: Vec<u8>,
    up_key_id: u32,
    up: SealReceiver,
    down: SealSender,
    expires_ns: u64,
}

struct Running {
    query: QueryId,
    /// The sealed `seq` of the attempt that owns `query`.
    seq: u64,
    answers: Vec<Stored>,
    bytes: usize,
    /// Whether `answers` holds every reply so far; once a prefix overflows it is dropped.
    replayable: bool,
    next_index: u32,
    last_sent_ns: u64,
}

/// Control acknowledgements a connection keeps for a retried keep-alive or cancel.
const CONTROL_ACKS: usize = 16;

struct Connection {
    generation: u32,
    name: ParticipantId,
    key: [u8; 32],
    suite: Suite,
    up_key_id: u32,
    up: SealReceiver,
    down: SealSender,
    last_heard_ns: u64,
    /// When its last authenticated message came: link motion holds it only so long past it.
    last_message_ns: u64,
    /// Calls run in id order (an env); otherwise within [`ReplayWindow`]'s reach.
    ordered: bool,
    calls: ReplayWindow,
    controls: ReplayWindow,
    /// Calls cancelled before they arrived.
    cancelled: BTreeSet<u64>,
    acks: VecDeque<(u64, Stored)>,
    running: BTreeMap<u64, Running>,
    /// The bytes of `running`'s kept answers.
    retained: usize,
    done: ReplyWindow,
    /// The requests with parts of an answer handed over to send, each part wanted while its
    /// entry lives ([`Outgoing::is_wanted`]).
    parted: BTreeMap<u64, Arc<()>>,
}

/// What each part of an answer to request `id` holds while it waits to be sent.
fn wanted(parted: &mut BTreeMap<u64, Arc<()>>, id: u64) -> Weak<()> {
    parted.retain(|_, unsent| Arc::weak_count(unsent) > 0);
    Arc::downgrade(parted.entry(id).or_default())
}

/// [`wanted`] for a retry, which sends every part again: those still waiting go unsent.
fn wanted_again(parted: &mut BTreeMap<u64, Arc<()>>, id: u64) -> Weak<()> {
    parted.remove(&id);
    wanted(parted, id)
}

impl Connection {
    /// Records call `id` as arrived: false if it may not run (seen, too old, or below the
    /// highest call of an ordered connection).
    fn arrive(&mut self, id: u64) -> bool {
        if self.ordered && id <= self.calls.high() {
            return false;
        }
        self.calls.insert(id).is_ok()
    }

    fn cancel(
        &mut self,
        id: u64,
        target: u64,
        bound: usize,
        out: &mut Vec<ServerEvent>,
    ) -> Result<(), CtlError> {
        if target == 0 || target >= id {
            return Err(refused(
                CtlStatus::InvalidRequest,
                format!("cancel {id} names request {target}, not an earlier one"),
            ));
        }
        self.parted.remove(&target);
        if let Some(running) = self.running.remove(&target) {
            self.retained -= running.bytes;
            out.push(ServerEvent::Cancel {
                generation: self.generation,
                request_id: target,
            });
            out.push(ServerEvent::Finish {
                query: running.query,
            });
            return Ok(());
        }
        let (calls, ordered) = (self.calls, self.ordered);
        let may_arrive = |t: u64| calls.check(t).is_ok() && (!ordered || t > calls.high());
        if !may_arrive(target) {
            return Ok(());
        }
        self.cancelled.retain(|t| may_arrive(*t));
        if self.cancelled.len() >= bound {
            return Err(refused(
                CtlStatus::Busy,
                format!("{bound} cancels already wait for their requests"),
            ));
        }
        self.cancelled.insert(target);
        Ok(())
    }

    fn keep_ack(&mut self, id: u64, ack: Stored) {
        if self.acks.len() >= CONTROL_ACKS {
            self.acks.pop_front();
        }
        self.acks.push_back((id, ack));
    }
}

enum Dropped {
    Unauthenticated,
    Malformed,
}

/// The most features (supported and required together) a server states in its accept.
pub const MAX_FEATURES: usize = 32;
/// The longest feature a server states, in bytes.
pub const MAX_FEATURE_BYTES: usize = 128;

/// A handshake refused: the refusal, and whether its reply names the server's suites.
struct Refusal {
    err: CtlError,
    name_suites: bool,
}

impl From<CtlError> for Refusal {
    fn from(err: CtlError) -> Self {
        Self {
            err,
            name_suites: false,
        }
    }
}

/// The suite of a pair handshake: its choice, when the offer is canonical and the choice is the
/// best suite of the offer that `allowed` holds; otherwise the refusal, naming `allowed`.
fn choose(
    address: &Address,
    request: &crate::wire::channel::ChannelHandshake,
    allowed: &Suites,
) -> Result<Suite, Refusal> {
    let server = &address.server;
    let incompatible = |message: String| Refusal {
        err: refused(CtlStatus::Incompatible, message),
        name_suites: true,
    };
    if let Err(err) = suite::check_offer(request.suite, &request.offered_suites) {
        if request.suite == 0 {
            return Err(incompatible(format!(
                "{err}; server {server} allows the suites {allowed}"
            )));
        }
        return Err(refused(CtlStatus::InvalidRequest, err).into());
    }
    let best = suite::best_common(&request.offered_suites, allowed);
    match best {
        Some(best) if best.id() == request.suite => Ok(best),
        Some(best) => Err(incompatible(format!(
            "client {} chose {} from its offer {}; server {server} allows {allowed}, so the \
             best both allow is {best}",
            request.client,
            suite::describe_ids(&[request.suite]),
            suite::describe_ids(&request.offered_suites),
        ))),
        None => Err(incompatible(format!(
            "client {} offers the suites {}; server {server} allows {allowed}, and they share \
             none",
            request.client,
            suite::describe_ids(&request.offered_suites),
        ))),
    }
}

fn refused(status: CtlStatus, message: impl core::fmt::Display) -> CtlError {
    CtlError::new(status, message)
}

enum Decoded {
    Request {
        request: ChannelRequest,
        seq: u64,
    },
    Oversized {
        request_id: u64,
        len: usize,
    },
    /// Authenticated, but not a request this build reads (a newer operation, say).
    Undecodable {
        request_id: u64,
        why: WireError,
    },
}

/// Decodes an authenticated `msg`, only if its body is within `max_body` bytes.
fn decode(header: Header, msg: Vec<u8>, max_body: u32) -> Result<Decoded, Dropped> {
    let len = msg.len();
    let body = &msg[HEADER_LEN..len - TAG_LEN];
    if u64::try_from(body.len()).map_or(true, |n| n > u64::from(max_body)) {
        return match codec::peek_channel_request_id(body) {
            Some(request_id) if request_id != 0 => Ok(Decoded::Oversized {
                request_id,
                len: body.len(),
            }),
            _ => Err(Dropped::Malformed),
        };
    }
    let body = Bytes::from(msg).slice(HEADER_LEN..len - TAG_LEN);
    let request = match codec::decode_channel_request(body.clone()) {
        Ok(request) => request,
        Err(why) => {
            return match codec::peek_channel_request_id(&body) {
                Some(request_id) if request_id != 0 => Ok(Decoded::Undecodable { request_id, why }),
                _ => Err(Dropped::Malformed),
            };
        }
    };
    if request_kind(request.op.is_call()) != header.kind {
        return Err(Dropped::Malformed);
    }
    Ok(Decoded::Request {
        request,
        seq: header.seq,
    })
}

/// Decodes an authenticated body held where it arrived, as [`decode`] does.
fn decode_received<B: bytes::Buf + Clone>(
    header: Header,
    body: B,
    max_body: u32,
) -> Result<Decoded, Dropped> {
    let len = body.remaining();
    let peek = |body: B| {
        let mut whole = vec![0; body.remaining()];
        body.clone().copy_to_slice(&mut whole);
        codec::peek_channel_request_id(&whole)
    };
    if u64::try_from(len).map_or(true, |n| n > u64::from(max_body)) {
        return match peek(body) {
            Some(request_id) if request_id != 0 => Ok(Decoded::Oversized { request_id, len }),
            _ => Err(Dropped::Malformed),
        };
    }
    let request = match codec::decode_channel_request(body.clone()) {
        Ok(request) => request,
        Err(why) => {
            return match peek(body) {
                Some(request_id) if request_id != 0 => Ok(Decoded::Undecodable { request_id, why }),
                _ => Err(Dropped::Malformed),
            };
        }
    };
    if request_kind(request.op.is_call()) != header.kind {
        return Err(Dropped::Malformed);
    }
    Ok(Decoded::Request {
        request,
        seq: header.seq,
    })
}

/// A sealed request on its way in ([`ChannelServer::inbound`]): [`open`](Self::open) it
/// without the server's lock, then hand it to [`ChannelServer::receive_inbound`].
pub struct Inbound {
    step: Step,
}

enum Step {
    Malformed,
    UnknownKey(Header),
    Unauthenticated,
    Opening {
        msg: Vec<u8>,
        opening: Opening,
        keyexpr: Arc<str>,
        max_body: u32,
    },
    OpeningReceived {
        msg: Box<dyn Received>,
        opening: Opening,
        keyexpr: Arc<str>,
        max_body: u32,
    },
    Opened {
        header: Header,
        decoded: Result<Decoded, Dropped>,
    },
}

impl core::fmt::Debug for Inbound {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let step = match &self.step {
            Step::Malformed => "malformed",
            Step::UnknownKey(_) => "unknown key",
            Step::Unauthenticated => "unauthenticated",
            Step::Opening { .. } | Step::OpeningReceived { .. } => "opening",
            Step::Opened { .. } => "opened",
        };
        f.debug_struct("Inbound").field("step", &step).finish()
    }
}

impl Inbound {
    /// The key and kind it came under, once its header was read: each pair is admitted in its
    /// own order.
    pub fn lane(&self) -> Option<(u32, Kind)> {
        match &self.step {
            Step::Opening { opening, .. } | Step::OpeningReceived { opening, .. } => {
                Some((opening.header().key_id, opening.header().kind))
            }
            Step::Opened { header, .. } => Some((header.key_id, header.kind)),
            Step::Malformed | Step::UnknownKey(_) | Step::Unauthenticated => None,
        }
    }

    /// Verifies (and decrypts) the message and decodes it: the pass over its whole body,
    /// which needs no access to the server.
    #[must_use]
    pub fn open(self) -> Self {
        let (mut msg, opening, keyexpr, max_body) = match self.step {
            Step::Opening {
                msg,
                opening,
                keyexpr,
                max_body,
            } => (msg, opening, keyexpr, max_body),
            Step::OpeningReceived {
                msg,
                opening,
                keyexpr,
                max_body,
            } => {
                let header = *opening.header();
                let step = read(msg.as_ref(), |msg| {
                    match opening.finish_segments(&keyexpr, msg) {
                        Ok(Body::Clear(body)) => Step::Opened {
                            header,
                            decoded: decode_received(header, body, max_body),
                        },
                        Ok(Body::Decrypted(body)) => Step::Opened {
                            header,
                            decoded: decode_received(header, body, max_body),
                        },
                        Err(_) => Step::Unauthenticated,
                    }
                })
                .unwrap_or(Step::Malformed);
                return Self { step };
            }
            step => return Self { step },
        };
        let step = match opening.finish(&keyexpr, &mut msg) {
            Ok(opened) => {
                let header = opened.header;
                Step::Opened {
                    header,
                    decoded: decode(header, msg, max_body),
                }
            }
            Err(_) => Step::Unauthenticated,
        };
        Self { step }
    }
}

fn undecodable(why: &WireError) -> CtlError {
    refused(
        CtlStatus::Unsupported,
        format!("a request this server does not read: {why}"),
    )
}

/// Zeroes the session authority fields a pair ignores, so a handler cannot act on them.
fn strip_authority(operation: &mut Operation) {
    if let Operation::Env(env) = operation {
        env.request_id = 0;
        match &mut env.op {
            LockstepOp::Step(step) => {
                step.epoch = Epoch(0);
                step.lease_token = LeaseToken(0);
            }
            LockstepOp::Reset(reset) => {
                reset.epoch = Epoch(0);
                reset.lease_token = LeaseToken(0);
            }
            LockstepOp::Render(_)
            | LockstepOp::Probe
            | LockstepOp::Play(_)
            | LockstepOp::Plan(_) => {}
        }
    }
}

fn oversized(len: usize, max: u32) -> CtlError {
    refused(
        CtlStatus::InvalidRequest,
        format!("a request of {len} bytes, over the limit of {max}"),
    )
}

fn stored(reply: &ChannelReply) -> Stored {
    Stored {
        kind: reply_kind(reply.is_answer()),
        plain: Plain::new(codec::ChannelMessage::reply(reply)),
    }
}

fn final_reply(request_id: u64, result: Result<Option<ChannelBody>, CtlError>) -> ChannelReply {
    ChannelReply {
        request_id,
        result,
        index: 0,
        last: true,
    }
}

/// Sends `reply` on `query`, its sequence number taken: false, with nothing sent, once the
/// sender is exhausted.
#[must_use]
fn send(
    down: &mut SealSender,
    keyexpr: &Arc<str>,
    query: QueryId,
    reply: &Stored,
    last: bool,
    out: &mut Vec<ServerEvent>,
) -> bool {
    send_all(
        down,
        keyexpr,
        query,
        core::slice::from_ref(reply),
        last,
        None,
        out,
    )
}

/// [`send`] for a query no running request owns: it is finished if the seal fails.
fn send_or_finish(
    down: &mut SealSender,
    keyexpr: &Arc<str>,
    query: QueryId,
    reply: &Stored,
    out: &mut Vec<ServerEvent>,
) {
    if !send(down, keyexpr, query, reply, true, out) {
        out.push(ServerEvent::Finish { query });
    }
}

/// [`send`] for several replies, the final one `last`, each dropped unsent once `wanted` is
/// gone.
#[must_use]
fn send_all(
    down: &mut SealSender,
    keyexpr: &Arc<str>,
    query: QueryId,
    replies: &[Stored],
    last: bool,
    wanted: Option<&Weak<()>>,
    out: &mut Vec<ServerEvent>,
) -> bool {
    replies.iter().enumerate().all(|(i, reply)| {
        let Ok(sealing) = down.begin(reply.kind) else {
            return false;
        };
        let mut message = Outgoing::new(sealing, keyexpr, reply.plain.clone());
        message.wanted = wanted.cloned();
        out.push(ServerEvent::Send {
            query,
            message,
            last: last && i + 1 == replies.len(),
        });
        true
    })
}

/// A pair server: see the [module docs](super).
pub struct ChannelServer {
    identity: StaticKeypair,
    config: ServerConfig,
    request_key: Arc<str>,
    last_generation: u32,
    last_key_id: u32,
    candidates: VecDeque<Candidate>,
    /// The up key ids of candidates dropped at the bound, newest last, each answered with one
    /// hint at most.
    evicted: VecDeque<u32>,
    live: Vec<Connection>,
    counters: ServerCounters,
}

impl core::fmt::Debug for ChannelServer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ChannelServer")
            .field("address", &self.config.address)
            .field("candidates", &self.candidates.len())
            .field(
                "live",
                &self.live.iter().map(|c| c.generation).collect::<Vec<_>>(),
            )
            .finish_non_exhaustive()
    }
}

impl ChannelServer {
    /// A server with static key `identity`, serving as `config` says.
    pub fn new(identity: StaticKeypair, mut config: ServerConfig) -> Self {
        config.limits.idle_timeout_ms = config.limits.idle_timeout_ms.max(MIN_IDLE_TIMEOUT_MS);
        config.candidates = config.candidates.clamp(1, MAX_CANDIDATES);
        let request_key = Arc::from(config.address.request_key());
        Self {
            identity,
            config,
            request_key,
            last_generation: 0,
            last_key_id: 0,
            candidates: VecDeque::new(),
            evicted: VecDeque::new(),
            live: Vec::new(),
            counters: ServerCounters::default(),
        }
    }

    /// Its configuration, with the idle timeout at least the floor.
    pub fn config(&self) -> &ServerConfig {
        &self.config
    }

    /// The key it answers requests on (`l/{name}` or `m/{name}`).
    pub fn request_key(&self) -> &str {
        &self.request_key
    }

    /// What it dropped without answering.
    pub fn counters(&self) -> ServerCounters {
        self.counters
    }

    /// The generations of its live connections, oldest first.
    pub fn live(&self) -> Vec<u32> {
        self.live.iter().map(|c| c.generation).collect()
    }

    /// The name and static key of live connection `generation`'s client.
    pub fn client(&self, generation: u32) -> Option<(&ParticipantId, &[u8; 32])> {
        self.connection(generation).map(|c| (&c.name, &c.key))
    }

    /// The crypto suite live connection `generation`'s handshake ran.
    pub fn suite(&self, generation: u32) -> Option<Suite> {
        self.connection(generation).map(|c| c.suite)
    }

    /// The key live connection `generation`'s replies are sealed under
    /// ([`Outgoing::key_id`]).
    pub fn down_key_id(&self, generation: u32) -> Option<u32> {
        self.connection(generation).map(|c| c.down.key_id())
    }

    /// Seals `reply` under live connection `generation`'s down key as it is, bypassing every
    /// check, as another implementation might.
    #[cfg(test)]
    pub(super) fn seal_raw(&mut self, generation: u32, reply: &ChannelReply) -> Vec<u8> {
        self.seal_as(generation, stored(reply).kind, reply)
    }

    /// [`seal_raw`](Self::seal_raw) under `kind`, whatever the reply is.
    #[cfg(test)]
    pub(super) fn seal_as(
        &mut self,
        generation: u32,
        kind: crate::crypto::Kind,
        reply: &ChannelReply,
    ) -> Vec<u8> {
        self.seal_bytes(generation, kind, &codec::encode_channel_reply(reply))
    }

    /// Seals `body` under `kind` as it is.
    #[cfg(test)]
    pub(super) fn seal_bytes(
        &mut self,
        generation: u32,
        kind: crate::crypto::Kind,
        body: &[u8],
    ) -> Vec<u8> {
        let key = &self.request_key;
        let connection = self
            .live
            .iter_mut()
            .find(|c| c.generation == generation)
            .expect("live");
        connection.down.seal(kind, key, body).expect("seal")
    }

    #[cfg(test)]
    pub(super) fn exhaust(&mut self, generation: u32, kind: crate::crypto::Kind) {
        let connection = self.live.iter_mut().find(|c| c.generation == generation);
        connection.expect("live").down.set_next(kind, 0);
    }

    #[cfg(test)]
    pub(super) fn set_next_index(&mut self, generation: u32, request_id: u64, index: u32) {
        let connection = self.live.iter_mut().find(|c| c.generation == generation);
        let running = connection.expect("live").running.get_mut(&request_id);
        running.expect("running").next_index = index;
    }

    /// How many handshakes wait for their hello.
    pub fn candidates(&self) -> usize {
        self.candidates.len()
    }

    fn idle_ns(&self) -> u64 {
        u64::from(self.config.limits.idle_timeout_ms) * 1_000_000
    }

    fn working_ns(&self) -> u64 {
        self.idle_ns() / 4
    }

    fn connection(&self, generation: u32) -> Option<&Connection> {
        self.live.iter().find(|c| c.generation == generation)
    }

    /// Answers a `HandshakeRequest` received on `hs` at `now_ns`: msg 2 carrying the accept and
    /// a new candidate, or a refusal (`INVALID_REQUEST` for bytes that are not one,
    /// `INCOMPATIBLE` for another profile or pair revision, `UNAUTHENTICATED` for a msg 1 that
    /// fails to authenticate or a client key it does not accept, `UNSUPPORTED` once every
    /// generation or key id is used).
    ///
    /// A request that names another server is refused `UNAUTHENTICATED` at once, before any key
    /// exchange: on the shared `hs` the named server's msg 2 is the answer that authenticates,
    /// and this refusal reaches the client only when no such server answers.
    pub fn handshake(&mut self, rng: &mut dyn Rng, request: &[u8], now_ns: u64) -> HandshakeAnswer {
        let suites = self.config.suites.clone();
        let decoded = Self::read_handshake(request);
        if let Ok(decoded) = &decoded
            && let Some(other) = decoded
                .server
                .as_ref()
                .filter(|named| **named != self.config.address.server)
        {
            self.counters.elsewhere += 1;
            let err = refused(
                CtlStatus::Unauthenticated,
                format!(
                    "this is {}, not {other}: the address names another server",
                    self.config.address.server
                ),
            );
            return HandshakeAnswer {
                reply: codec::encode_handshake_reply(&Err(err.clone())),
                result: Err(err),
            };
        }
        match decoded.and_then(|decoded| self.accept(rng, decoded, &suites, now_ns)) {
            Ok((msg2, generation)) => HandshakeAnswer {
                reply: codec::encode_handshake_reply(&Ok(msg2)),
                result: Ok(generation),
            },
            Err(Refusal { err, name_suites }) => {
                self.counters.refused_handshakes += 1;
                let reply = if name_suites {
                    codec::encode_handshake_refusal_with_suites(&err, &suites.ids())
                } else {
                    codec::encode_handshake_reply(&Err(err.clone()))
                };
                HandshakeAnswer {
                    reply,
                    result: Err(err),
                }
            }
        }
    }

    /// The size bound, then one decoding whose repeated fields are bounded before they are read.
    fn read_handshake(request: &[u8]) -> Result<crate::wire::channel::ChannelHandshake, Refusal> {
        if request.len() > MAX_HANDSHAKE_REQUEST_BYTES {
            return Err(refused(
                CtlStatus::InvalidRequest,
                format!("a handshake over {MAX_HANDSHAKE_REQUEST_BYTES} bytes"),
            )
            .into());
        }
        codec::decode_channel_handshake(request)
            .map_err(|err| refused(CtlStatus::InvalidRequest, err).into())
    }

    /// Checks, after the size bound, the decoding and the named server: the profile, the pair
    /// revision, the suite rule, the suite's msg 1 length, then the handshake.
    fn accept(
        &mut self,
        rng: &mut dyn Rng,
        request: crate::wire::channel::ChannelHandshake,
        allowed: &Suites,
        now_ns: u64,
    ) -> Result<(Vec<u8>, u32), Refusal> {
        self.expire(now_ns);
        if let Err(why) = self.config.check() {
            return Err(refused(CtlStatus::Unsupported, why).into());
        }
        let address = &self.config.address;
        if request.profile != Profile::Pair {
            return Err(refused(
                CtlStatus::Incompatible,
                format!(
                    "{} ({}) is served here, and no robot, controller or other server can join it",
                    address.server, address.kind
                ),
            )
            .into());
        }
        if let Some(why) = pair_revision_mismatch(
            &format!("client {}", request.client),
            request.pair_revision,
            &format!("server {}", address.server),
        ) {
            return Err(refused(CtlStatus::Incompatible, why).into());
        }
        let suite = choose(address, &request, allowed)?;
        if request.noise.len() != suite.msg1_len() {
            return Err(refused(
                CtlStatus::InvalidRequest,
                format!(
                    "msg 1 is {} bytes; a {suite} msg 1 is {}",
                    request.noise.len(),
                    suite.msg1_len()
                ),
            )
            .into());
        }
        if let Some(held) = self.candidates.iter().find(|c| {
            c.msg1 == request.noise
                && c.name == request.client
                && c.suite == suite
                && c.offer == request.offered_suites
        }) {
            return Ok((held.msg2.clone(), held.generation));
        }
        let prologue = address
            .prologue(&request.client, suite.id(), &request.offered_suites)
            .map_err(|_| refused(CtlStatus::InvalidRequest, "a name over 65535 bytes"))?;
        let responder =
            IkResponder::read_request_suite(suite, rng, &self.identity, &prologue, &request.noise)
                .map_err(|err| {
                    refused(
                        CtlStatus::Unauthenticated,
                        format!(
                            "the handshake failed ({err}): the address is stale or names another \
                         server"
                        ),
                    )
                })?;
        let key = *responder.initiator_static();
        if !self.config.clients.admits(&key) {
            return Err(refused(
                CtlStatus::Unauthenticated,
                "this client's key is not accepted",
            )
            .into());
        }
        let exhausted = || {
            refused(
                CtlStatus::Unsupported,
                "this server has issued every generation or key id; restart it",
            )
        };
        let generation = self.last_generation.checked_add(1).ok_or_else(exhausted)?;
        let up_key_id = self.last_key_id.checked_add(1).ok_or_else(exhausted)?;
        let down_key_id = up_key_id.checked_add(1).ok_or_else(exhausted)?;
        let accept = ChannelAccept {
            profile: Profile::Pair,
            server_kind: Some(address.kind),
            generation,
            up_key_id,
            down_key_id,
            security: Some(self.config.security),
            limits: Some(self.config.limits),
            supports: self.config.supports.clone(),
            requires: self.config.requires.clone(),
            pair_revision: PAIR_REVISION,
            wire_revision: WIRE_REVISION,
            suites: allowed.ids(),
        };
        let (msg2, keys) = responder
            .accept(&codec::encode_channel_accept(&accept))
            .map_err(|err| refused(CtlStatus::Unauthenticated, err))?;
        self.last_generation = generation;
        self.last_key_id = down_key_id;
        let (down, up) = keys.into_pair_server(up_key_id, down_key_id, self.config.security);
        while self.candidates.len() >= self.config.candidates {
            if let Some(evicted) = self.candidates.pop_front() {
                self.remember_evicted(evicted.up_key_id);
            }
            self.counters.candidates_evicted += 1;
        }
        self.candidates.push_back(Candidate {
            generation,
            name: request.client,
            key,
            suite,
            offer: request.offered_suites,
            msg1: request.noise,
            msg2: msg2.clone(),
            up_key_id,
            up,
            down,
            expires_ns: now_ns.saturating_add(self.config.handshake_timeout_ns),
        });
        Ok((msg2, generation))
    }

    /// Ends every connection idle at `now_ns`, so nothing later in the same call reaches it.
    fn expire_idle(&mut self, now_ns: u64, out: &mut Vec<ServerEvent>) {
        let idle = self.idle_ns();
        while let Some(at) = self
            .live
            .iter()
            .position(|c| now_ns.saturating_sub(c.last_heard_ns) >= idle)
        {
            self.end(at, EndReason::Idle, out);
        }
    }

    fn remember_evicted(&mut self, up_key_id: u32) {
        if self.evicted.len() >= EVICTED_REMEMBERED {
            self.evicted.pop_front();
        }
        self.evicted.push_back(up_key_id);
    }

    /// A hello under a candidate dropped at the bound: the clear hint to redial, once. Any
    /// other message under a key id it does not hold is dropped unanswered.
    fn unknown(&mut self, header: Option<Header>, query: QueryId, out: &mut Vec<ServerEvent>) {
        let evicted = header
            .filter(|header| header.kind == Kind::ChannelControl)
            .and_then(|header| self.evicted.iter().position(|id| *id == header.key_id));
        let Some(at) = evicted else {
            self.counters.unknown_key += 1;
            out.push(ServerEvent::Finish { query });
            return;
        };
        self.evicted.remove(at);
        self.counters.retry_hints += 1;
        out.push(ServerEvent::Hint {
            query,
            reply: retry_hint(&self.config.address.server),
        });
    }

    fn expire(&mut self, now_ns: u64) {
        let before = self.candidates.len();
        self.candidates.retain(|c| c.expires_ns > now_ns);
        self.counters.candidates_expired += (before - self.candidates.len()) as u64;
    }

    /// Takes a sealed request received on the request key as `query` at `now_ns`: the three
    /// steps of [`inbound`](Self::inbound), [`Inbound::open`] and
    /// [`receive_inbound`](Self::receive_inbound) in one.
    ///
    /// Every query ends in exactly one `Send { last: true }` or `Finish`, from this call or a
    /// later one. A message under an unknown key id, or one that fails to open or decode, is
    /// counted ([`counters`](Self::counters)) and finished unanswered.
    pub fn receive(&mut self, query: QueryId, msg: Vec<u8>, now_ns: u64) -> Vec<ServerEvent> {
        let inbound = self.inbound(msg).open();
        self.receive_inbound(query, inbound, now_ns)
    }

    /// Starts taking a sealed request: finds its key and checks its header and replay window,
    /// without a pass over its body. [`Inbound::open`] it next, outside the server's lock.
    pub fn inbound(&self, msg: Vec<u8>) -> Inbound {
        let Ok(header) = Header::parse(&msg) else {
            return Inbound {
                step: Step::Malformed,
            };
        };
        let up = self
            .live
            .iter()
            .find(|c| c.up_key_id == header.key_id)
            .map(|c| &c.up)
            .or_else(|| {
                self.candidates
                    .iter()
                    .find(|c| c.up_key_id == header.key_id)
                    .map(|c| &c.up)
            });
        let step = match up.map(|up| up.begin_parsed(header)) {
            None => Step::UnknownKey(header),
            Some(Err(_)) => Step::Unauthenticated,
            Some(Ok(opening)) => Step::Opening {
                msg,
                opening,
                keyexpr: self.request_key.clone(),
                max_body: self.config.limits.max_message_bytes,
            },
        };
        Inbound { step }
    }

    /// [`inbound`](Self::inbound) for a request held in the buffers it arrived in: an
    /// integrity-only one is verified there and never joined into one buffer.
    pub fn inbound_received(&self, msg: Box<dyn Received>) -> Inbound {
        let Some(Ok(header)) = read(msg.as_ref(), Header::parse_segments) else {
            return Inbound {
                step: Step::Malformed,
            };
        };
        let up = self
            .live
            .iter()
            .find(|c| c.up_key_id == header.key_id)
            .map(|c| &c.up)
            .or_else(|| {
                self.candidates
                    .iter()
                    .find(|c| c.up_key_id == header.key_id)
                    .map(|c| &c.up)
            });
        let step = match up.map(|up| up.begin_parsed(header)) {
            None => Step::UnknownKey(header),
            Some(Err(_)) => Step::Unauthenticated,
            Some(Ok(opening)) => Step::OpeningReceived {
                msg,
                opening,
                keyexpr: self.request_key.clone(),
                max_body: self.config.limits.max_message_bytes,
            },
        };
        Inbound { step }
    }

    /// Takes a request [`inbound`](Self::inbound) gave as `query` at `now_ns` (opening it
    /// first if it was not), as [`receive`](Self::receive) does. A connection that ended
    /// meanwhile drops it, counted as an unknown key.
    pub fn receive_inbound(
        &mut self,
        query: QueryId,
        inbound: Inbound,
        now_ns: u64,
    ) -> Vec<ServerEvent> {
        self.receive_into(query, inbound, now_ns, Vec::with_capacity(1))
    }

    /// [`receive_inbound`](Self::receive_inbound), its events appended to `out`, so a caller
    /// that keeps `out` allocates nothing for them.
    pub fn receive_inbound_into(
        &mut self,
        query: QueryId,
        inbound: Inbound,
        now_ns: u64,
        out: &mut Vec<ServerEvent>,
    ) {
        *out = self.receive_into(query, inbound, now_ns, core::mem::take(out));
    }

    fn receive_into(
        &mut self,
        query: QueryId,
        inbound: Inbound,
        now_ns: u64,
        mut out: Vec<ServerEvent>,
    ) -> Vec<ServerEvent> {
        self.expire(now_ns);
        self.expire_idle(now_ns, &mut out);
        let (header, decoded) = match inbound.open().step {
            Step::Opened { header, decoded } => (header, decoded),
            Step::Malformed => return self.drop_query(Dropped::Malformed, query, out),
            Step::Unauthenticated | Step::Opening { .. } | Step::OpeningReceived { .. } => {
                return self.drop_query(Dropped::Unauthenticated, query, out);
            }
            Step::UnknownKey(header) => {
                self.unknown(Some(header), query, &mut out);
                return out;
            }
        };
        let id = header.key_id;
        if let Some(at) = self.live.iter().position(|c| c.up_key_id == id) {
            if self.live[at].up.commit(&header).is_err() {
                return self.drop_query(Dropped::Unauthenticated, query, out);
            }
            self.on_live(at, query, decoded, now_ns, &mut out);
        } else if let Some(at) = self.candidates.iter().position(|c| c.up_key_id == id) {
            if self.candidates[at].up.commit(&header).is_err() {
                return self.drop_query(Dropped::Unauthenticated, query, out);
            }
            self.on_candidate(at, query, decoded, now_ns, &mut out);
        } else {
            self.unknown(Some(header), query, &mut out);
        }
        out
    }

    fn drop_query(
        &mut self,
        dropped: Dropped,
        query: QueryId,
        mut out: Vec<ServerEvent>,
    ) -> Vec<ServerEvent> {
        self.count(dropped);
        out.push(ServerEvent::Finish { query });
        out
    }

    fn count(&mut self, dropped: Dropped) {
        match dropped {
            Dropped::Unauthenticated => self.counters.unauthenticated += 1,
            Dropped::Malformed => self.counters.malformed += 1,
        }
    }

    fn on_candidate(
        &mut self,
        at: usize,
        query: QueryId,
        decoded: Result<Decoded, Dropped>,
        now_ns: u64,
        out: &mut Vec<ServerEvent>,
    ) {
        let max = self.config.limits.max_message_bytes;
        let candidate = &mut self.candidates[at];
        let request = match decoded {
            Ok(Decoded::Request { request, .. }) => request,
            Ok(Decoded::Oversized { request_id, len }) => {
                let reply = stored(&final_reply(request_id, Err(oversized(len, max))));
                send_or_finish(&mut candidate.down, &self.request_key, query, &reply, out);
                self.candidates.remove(at);
                return;
            }
            Ok(Decoded::Undecodable { request_id, why }) => {
                self.counters.malformed += 1;
                let reply = stored(&final_reply(request_id, Err(undecodable(&why))));
                send_or_finish(&mut candidate.down, &self.request_key, query, &reply, out);
                self.candidates.remove(at);
                return;
            }
            Err(dropped) => {
                self.count(dropped);
                out.push(ServerEvent::Finish { query });
                return;
            }
        };
        let ChannelOp::Hello(hello) = &request.op else {
            self.counters.malformed += 1;
            out.push(ServerEvent::Finish { query });
            return;
        };
        let missing = missing_features(&hello.requires, &self.config.supports);
        let lacking = missing_features(&self.config.requires, &hello.supports);
        let Some(mut candidate) = self.candidates.remove(at) else {
            return;
        };
        let id = request.request_id;
        let refusal = if id == 0 {
            Some(refused(CtlStatus::InvalidRequest, "request ids start at 1"))
        } else if let Some(why) = pair_revision_mismatch(
            &format!("client {}", candidate.name),
            hello.pair_revision,
            &format!("server {}", self.config.address.server),
        ) {
            Some(refused(CtlStatus::Incompatible, why))
        } else if !missing.is_empty() {
            Some(refused(
                CtlStatus::Incompatible,
                format!(
                    "the client requires {missing:?}, which server {} lacks",
                    self.config.address.server
                ),
            ))
        } else if !lacking.is_empty() {
            Some(refused(
                CtlStatus::Incompatible,
                format!(
                    "server {} requires {lacking:?}, which the client lacks",
                    self.config.address.server
                ),
            ))
        } else {
            self.admit(&candidate, out)
        };
        if let Some(err) = refusal {
            let reply = stored(&final_reply(id, Err(err)));
            send_or_finish(&mut candidate.down, &self.request_key, query, &reply, out);
            return;
        }
        let mut calls = ReplayWindow::new();
        let _ = calls.insert(id);
        let mut connection = Connection {
            generation: candidate.generation,
            name: candidate.name,
            key: candidate.key,
            suite: candidate.suite,
            up_key_id: candidate.up_key_id,
            up: candidate.up,
            down: candidate.down,
            last_heard_ns: now_ns,
            last_message_ns: now_ns,
            ordered: self.config.address.kind == ServerKind::Env,
            calls,
            controls: ReplayWindow::new(),
            cancelled: BTreeSet::new(),
            acks: VecDeque::new(),
            running: BTreeMap::new(),
            retained: 0,
            done: ReplyWindow::new(
                self.config.limits.reply_window as usize,
                self.config.reply_window_bytes,
            ),
            parted: BTreeMap::new(),
        };
        out.push(ServerEvent::Opened {
            generation: connection.generation,
            client: connection.name.clone(),
            key: connection.key,
            suite: connection.suite,
            security: self.config.security,
        });
        let welcome = stored(&final_reply(
            id,
            Ok(Some(ChannelBody::Welcome(connection.generation))),
        ));
        send_or_finish(
            &mut connection.down,
            &self.request_key,
            query,
            &welcome,
            out,
        );
        connection.done.insert(id, vec![welcome]);
        self.live.push(connection);
    }

    /// Whether `candidate` may go live under the policy: `None`, after ending the connection
    /// it supersedes and dropping its identity's older candidates, or the refusal. An identity
    /// is a static key and a client name: every holder of one address derives the same key.
    fn admit(&mut self, candidate: &Candidate, out: &mut Vec<ServerEvent>) -> Option<CtlError> {
        let server = &self.config.address.server;
        match self.config.policy {
            Policy::Exclusive => {
                if let Some(live) = self.live.first() {
                    if live.key != candidate.key || live.name != candidate.name {
                        return Some(refused(
                            CtlStatus::Busy,
                            format!("{server} serves another client"),
                        ));
                    }
                    if live.generation > candidate.generation {
                        return Some(refused(
                            CtlStatus::Unauthenticated,
                            format!(
                                "generation {} is superseded by generation {}",
                                candidate.generation, live.generation
                            ),
                        ));
                    }
                    self.end(0, EndReason::Superseded(candidate.generation), out);
                }
                let before = self.candidates.len();
                self.candidates.retain(|c| {
                    c.key != candidate.key
                        || c.name != candidate.name
                        || c.generation > candidate.generation
                });
                self.counters.candidates_evicted += (before - self.candidates.len()) as u64;
                None
            }
            Policy::Shared { max } => (self.live.len() >= max).then(|| {
                refused(
                    CtlStatus::Busy,
                    format!("{server} serves {} clients, its most", self.live.len()),
                )
            }),
        }
    }

    fn on_live(
        &mut self,
        at: usize,
        query: QueryId,
        decoded: Result<Decoded, Dropped>,
        now_ns: u64,
        out: &mut Vec<ServerEvent>,
    ) {
        if !self.serve(at, query, decoded, now_ns, out) {
            self.exhausted(at, query, out);
        }
    }

    /// Ends live connection `at`, whose sender is exhausted, after finishing `query` unless a
    /// running request owns it (the end finishes those).
    fn exhausted(&mut self, at: usize, query: QueryId, out: &mut Vec<ServerEvent>) {
        if !self.live[at].running.values().any(|r| r.query == query) {
            out.push(ServerEvent::Finish { query });
        }
        self.end(at, EndReason::Exhausted, out);
    }

    /// Takes a message for live connection `at`: false if a reply to `query` could not be
    /// sealed.
    fn serve(
        &mut self,
        at: usize,
        query: QueryId,
        opened: Result<Decoded, Dropped>,
        now_ns: u64,
        out: &mut Vec<ServerEvent>,
    ) -> bool {
        let key = &self.request_key;
        let kind = self.config.address.kind;
        let max = self.config.limits.max_message_bytes;
        let max_in_flight = self.config.limits.max_in_flight as usize;
        let connection = &mut self.live[at];
        if opened.is_ok() {
            connection.last_heard_ns = connection.last_heard_ns.max(now_ns);
            connection.last_message_ns = now_ns;
        }
        let (request, seq) = match opened {
            Ok(Decoded::Request { request, seq }) => (request, seq),
            Ok(Decoded::Oversized { request_id, len }) => {
                let reply = stored(&final_reply(request_id, Err(oversized(len, max))));
                return send(&mut connection.down, key, query, &reply, true, out);
            }
            Ok(Decoded::Undecodable { request_id, why }) => {
                self.counters.malformed += 1;
                let reply = stored(&final_reply(request_id, Err(undecodable(&why))));
                return send(&mut self.live[at].down, key, query, &reply, true, out);
            }
            Err(dropped) => {
                self.count(dropped);
                out.push(ServerEvent::Finish { query });
                return true;
            }
        };
        let id = request.request_id;
        let refuse = |connection: &mut Connection, err: CtlError, keep: bool, out: &mut _| {
            let reply = stored(&final_reply(id, Err(err)));
            let sent = send(&mut connection.down, key, query, &reply, true, out);
            if sent && keep {
                connection.done.insert(id, vec![reply]);
            }
            sent
        };
        let stale = || {
            refused(
                CtlStatus::Expired,
                format!(
                    "request {id} is seen and no longer kept, or out of order: it is not run \
                     now, and any earlier outcome is unknown"
                ),
            )
        };
        if id == 0 {
            let err = refused(CtlStatus::InvalidRequest, "request ids start at 1");
            return refuse(connection, err, false, out);
        }
        let operation = match request.op {
            ChannelOp::Close => {
                let reply = stored(&final_reply(id, Ok(None)));
                send_or_finish(&mut connection.down, key, query, &reply, out);
                self.end(at, EndReason::Closed, out);
                return true;
            }
            op @ (ChannelOp::KeepAlive | ChannelOp::Cancel(_)) => {
                if let Some((_, ack)) = connection.acks.iter().find(|(a, _)| *a == id) {
                    let ack = ack.clone();
                    return send(&mut connection.down, key, query, &ack, true, out);
                }
                if connection.controls.insert(id).is_err() {
                    return refuse(connection, stale(), false, out);
                }
                let result = match op {
                    ChannelOp::Cancel(target) => connection.cancel(id, target, max_in_flight, out),
                    _ => Ok(()),
                };
                let ack = stored(&final_reply(id, result.map(|()| None)));
                let sent = send(&mut connection.down, key, query, &ack, true, out);
                connection.keep_ack(id, ack);
                return sent;
            }
            ChannelOp::Hello(_) => None,
            ChannelOp::Call(operation) => Some(operation),
        };
        if let Some(running) = connection.running.get_mut(&id) {
            if seq <= running.seq {
                out.push(ServerEvent::Finish { query });
                return true;
            } else if running.replayable {
                let old = core::mem::replace(&mut running.query, query);
                running.seq = seq;
                out.push(ServerEvent::Finish { query: old });
                let wanted = wanted_again(&mut connection.parted, id);
                return send_all(
                    &mut connection.down,
                    key,
                    query,
                    &running.answers,
                    false,
                    Some(&wanted),
                    out,
                );
            } else {
                let err = refused(
                    CtlStatus::Expired,
                    format!(
                        "request {id} still runs, but its earlier replies are no longer kept; \
                         its later replies go to the first query"
                    ),
                );
                return refuse(connection, err, false, out);
            }
        }
        if let Some(replies) = connection.done.get(id) {
            if replies.is_empty() {
                return refuse(connection, stale(), false, out);
            }
            let replies = replies.to_vec();
            let wanted = wanted_again(&mut connection.parted, id);
            let down = &mut connection.down;
            return send_all(down, key, query, &replies, true, Some(&wanted), out);
        }
        if !connection.arrive(id) {
            return refuse(connection, stale(), false, out);
        }
        let refusal = if connection.cancelled.remove(&id) {
            Some(refused(
                CtlStatus::Expired,
                format!("request {id} was cancelled before it arrived: it is not run"),
            ))
        } else {
            match &operation {
                None => Some(refused(
                    CtlStatus::InvalidRequest,
                    "the connection is already open",
                )),
                Some(operation) => match (operation, kind) {
                    (Operation::Env(_) | Operation::EnvDescribe, ServerKind::Model) => {
                        Some(refused(
                            CtlStatus::Unsupported,
                            "a model server does not run env requests",
                        ))
                    }
                    (Operation::Model(_), ServerKind::Env) => Some(refused(
                        CtlStatus::Unsupported,
                        "an env server does not run model requests",
                    )),
                    _ if connection.running.len() >= max_in_flight => Some(refused(
                        CtlStatus::Busy,
                        format!("{max_in_flight} calls are already in flight"),
                    )),
                    _ => None,
                },
            }
        };
        let (Some(mut operation), None) = (operation, &refusal) else {
            return refusal.is_none_or(|err| refuse(connection, err, true, out));
        };
        strip_authority(&mut operation);
        connection.running.insert(
            id,
            Running {
                query,
                seq,
                answers: Vec::with_capacity(1),
                bytes: 0,
                replayable: true,
                next_index: 0,
                last_sent_ns: now_ns,
            },
        );
        out.push(ServerEvent::Run {
            generation: connection.generation,
            request_id: id,
            operation,
        });
        true
    }

    /// Answers request `request_id` of connection `generation` at `now_ns` with an answer
    /// (`last` when it is the request's final one) or a refusal (always final). Nothing is
    /// sent for a request that is no longer running: cancelled, or its connection ended.
    ///
    /// The answers of a running request are kept for a retry up to the reply window's bytes;
    /// past that they are dropped and a retry of it is refused `EXPIRED`.
    pub fn reply(
        &mut self,
        generation: u32,
        request_id: u64,
        result: Result<Answer, CtlError>,
        last: bool,
        now_ns: u64,
    ) -> Vec<ServerEvent> {
        self.reply_to(
            generation,
            request_id,
            result,
            last,
            now_ns,
            Vec::with_capacity(1),
        )
    }

    /// [`reply`](Self::reply), its events appended to `out`, so a caller that keeps `out`
    /// allocates nothing for them.
    pub fn reply_into(
        &mut self,
        generation: u32,
        request_id: u64,
        result: Result<Answer, CtlError>,
        last: bool,
        now_ns: u64,
        out: &mut Vec<ServerEvent>,
    ) {
        let events = core::mem::take(out);
        *out = self.reply_to(generation, request_id, result, last, now_ns, events);
    }

    fn reply_to(
        &mut self,
        generation: u32,
        request_id: u64,
        result: Result<Answer, CtlError>,
        last: bool,
        now_ns: u64,
        mut out: Vec<ServerEvent>,
    ) -> Vec<ServerEvent> {
        self.expire_idle(now_ns, &mut out);
        let key = &self.request_key;
        let budget = self.config.reply_window_bytes;
        let Some(at) = self.live.iter().position(|c| c.generation == generation) else {
            return out;
        };
        let connection = &mut self.live[at];
        let Some(running) = connection.running.get_mut(&request_id) else {
            return out;
        };
        let index = running.next_index;
        let mut last = last || result.is_err();
        let reply = |result: Result<Answer, CtlError>, last| {
            stored(&ChannelReply {
                request_id,
                result: result.map(|answer| Some(ChannelBody::Answer(answer))),
                index,
                last,
            })
        };
        let answered = result.is_ok();
        let mut whole = reply(result, last);
        let mut count = match parts::count(whole.plain.len()) {
            count if answered => u32::try_from(count).unwrap_or(u32::MAX),
            _ => 1,
        };
        // The index after it must be left for the next answer, unless there is none.
        let full = index.checked_add(count - u32::from(last)).is_none();
        if full {
            let refusal = refused(
                CtlStatus::InvalidRequest,
                format!("request {request_id} has sent the most replies a request may"),
            );
            (whole, count, last) = (reply(Err(refusal), true), 1, true);
        }
        let (mut cut, mut wants) = (Vec::new(), None);
        if count > 1 {
            cut = parts::cut(&whole.plain, request_id, index, last);
            wants = Some(wanted(&mut connection.parted, request_id));
        }
        let replies = if cut.is_empty() {
            core::slice::from_ref(&whole)
        } else {
            &cut
        };
        let size: usize = replies.iter().map(|reply| reply.plain.len()).sum();
        let query = running.query;
        let down = &mut connection.down;
        if !send_all(down, key, query, replies, last, wants.as_ref(), &mut out) {
            self.exhausted(at, query, &mut out);
            return out;
        }
        if full {
            out.push(ServerEvent::Cancel {
                generation,
                request_id,
            });
        }
        if !last {
            running.next_index += count;
        }
        running.last_sent_ns = now_ns;
        if running.replayable {
            if connection.retained + size > budget {
                connection.retained -= running.bytes;
                running.answers = Vec::new();
                running.bytes = 0;
                running.replayable = false;
            } else {
                connection.retained += size;
                running.bytes += size;
                if cut.is_empty() {
                    running.answers.push(whole);
                } else {
                    running.answers.append(&mut cut);
                }
            }
        }
        if last && let Some(done) = connection.running.remove(&request_id) {
            connection.retained -= done.bytes;
            connection.done.insert(request_id, done.answers);
        }
        out
    }

    /// Advances to `now_ns`: drops expired candidates, closes idle connections and sends a
    /// working notice for each request that has had no reply for a quarter of the idle timeout.
    pub fn tick(&mut self, now_ns: u64) -> Vec<ServerEvent> {
        let mut out = Vec::with_capacity(1);
        self.expire(now_ns);
        self.expire_idle(now_ns, &mut out);
        let period = self.working_ns();
        let key = &self.request_key;
        let mut failed = Vec::new();
        for connection in &mut self.live {
            for (id, running) in &mut connection.running {
                if now_ns.saturating_sub(running.last_sent_ns) < period {
                    continue;
                }
                let notice = stored(&ChannelReply {
                    request_id: *id,
                    result: Ok(Some(ChannelBody::Working)),
                    index: running.next_index,
                    last: false,
                });
                if !send(
                    &mut connection.down,
                    key,
                    running.query,
                    &notice,
                    false,
                    &mut out,
                ) {
                    failed.push(connection.generation);
                    break;
                }
                running.last_sent_ns = now_ns;
            }
        }
        for generation in failed {
            if let Some(at) = self.live.iter().position(|c| c.generation == generation) {
                self.end(at, EndReason::Exhausted, &mut out);
            }
        }
        out
    }

    /// When [`tick`](Self::tick) next has work: a candidate expiring, a connection going idle
    /// or a working notice falling due. A time past `u64::MAX` never falls due.
    pub fn next_deadline(&self) -> Option<u64> {
        let idle = self.idle_ns();
        let period = self.working_ns();
        let candidates = self.candidates.iter().map(|c| c.expires_ns);
        let connections = self.live.iter().flat_map(|c| {
            core::iter::once(c.last_heard_ns.checked_add(idle))
                .chain(
                    c.running
                        .values()
                        .map(|r| r.last_sent_ns.checked_add(period)),
                )
                .flatten()
        });
        candidates.chain(connections).min()
    }

    /// The transport saw each `(generation, at_ns)` connection's client move bytes on its link
    /// at `at_ns`, while no message of it could arrive yet (a large request still on its way):
    /// its idle timeout counts from then, as from an authenticated message, but motion counts
    /// only up to `hold_ns` after its last authenticated message. Unknown generations are
    /// ignored. Returns when the first live connection falls idle from then on: a transport
    /// passes no motion (`&[]`) to learn whether any is due before it looks at its links.
    pub fn peer_active(&mut self, seen: &[(u32, u64)], hold_ns: u64) -> Option<u64> {
        let idle = self.idle_ns();
        let mut seen = seen.to_vec();
        seen.sort_unstable();
        self.live
            .iter_mut()
            .filter_map(|connection| {
                let from = seen.partition_point(|(g, _)| *g < connection.generation);
                let held = connection.last_message_ns.saturating_add(hold_ns);
                for (_, at) in seen[from..]
                    .iter()
                    .take_while(|(g, _)| *g == connection.generation)
                {
                    connection.last_heard_ns = connection.last_heard_ns.max((*at).min(held));
                }
                connection.last_heard_ns.checked_add(idle)
            })
            .min()
    }

    /// The transport reports connection `generation`'s client gone: the connection ends.
    pub fn peer_lost(&mut self, generation: u32) -> Vec<ServerEvent> {
        let mut out = Vec::with_capacity(1);
        if let Some(at) = self.live.iter().position(|c| c.generation == generation) {
            self.end(at, EndReason::PeerLost, &mut out);
        }
        out
    }

    fn end(&mut self, at: usize, reason: EndReason, out: &mut Vec<ServerEvent>) {
        let connection = self.live.remove(at);
        let mut cancelled = Vec::new();
        for (id, running) in connection.running {
            out.push(ServerEvent::Finish {
                query: running.query,
            });
            cancelled.push(id);
        }
        out.push(ServerEvent::Ended {
            generation: connection.generation,
            reason,
            cancelled,
        });
    }
}
