//! The client's side: the handshake and its accept checks, then requests, retries, replies
//! and the keep-alive schedule.

use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use bytes::Bytes;

use super::parts::{Data, Joined, Joining, fits, malformed};
use super::{
    Address, ChannelError, DEFAULT_SECURITY, MAX_HANDSHAKE_REPLY_BYTES, MIN_IDLE_TIMEOUT_MS,
    Outgoing, Plain, at_least, level_name, reply_kind, request_kind,
};
use super::{Received, read};
use crate::crypto::handshake::IkInitiator;
use crate::crypto::sealed::{Body, HEADER_LEN, Header, Opening, TAG_LEN};
use crate::crypto::suite::{self, Suite, Suites};
use crate::crypto::{
    Kind, OpenError, Rng, SealError, SealReceiver, SealSender, Security, StaticKeypair,
};
use crate::prelude::*;
use crate::wire::channel::{
    Answer, ChannelAccept, ChannelBody, ChannelHandshake, ChannelHello, ChannelLimits, ChannelOp,
    ChannelReply, ChannelRequest, Operation, Profile, ServerKind,
};
use crate::wire::codec;
use crate::wire::error::WireError;
use crate::wire::version::{
    PAIR_REVISION, WIRE_REVISION, missing_features, pair_client_features, pair_revision_mismatch,
};
use crate::wire::{CtlError, ParticipantId};

/// A pair client's configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClientConfig {
    /// The server it dials, and the kind it expects there.
    pub address: Address,
    /// Its own name, bound by the prologue.
    pub name: ParticipantId,
    /// The lowest payload level it accepts.
    pub min_security: Security,
    /// Features it implements, by default [`pair_client_features`].
    pub supports: Vec<String>,
    /// Features the server must implement.
    pub requires: Vec<String>,
    /// Its build, for the server's logs.
    pub build: String,
    /// The crypto suites it allows: its whole offer.
    pub suites: Suites,
    /// The suite it chooses from `suites`, the best it believes the server allows (`None`: the
    /// best of `suites`).
    pub suite: Option<Suite>,
    /// Dial even though every allowed suite has a post-quantum key exchange and `min_security`
    /// accepts integrity-only payloads, which such a key exchange does not protect.
    pub post_quantum_integrity: bool,
}

impl ClientConfig {
    /// The defaults for client `name` dialling `address`.
    pub fn new(address: Address, name: ParticipantId) -> Self {
        Self {
            address,
            name,
            min_security: DEFAULT_SECURITY,
            supports: pair_client_features(),
            requires: Vec::new(),
            build: String::new(),
            suites: Suites::default(),
            suite: None,
            post_quantum_integrity: false,
        }
    }

    /// The suite it chooses.
    ///
    /// # Errors
    /// [`ChannelError::Incompatible`] for a chosen suite outside its allow-list, or for an
    /// allow-list of post-quantum suites only beside an integrity-only minimum without
    /// `post_quantum_integrity`.
    pub fn chosen(&self) -> Result<Suite, ChannelError> {
        suite::check_policy(
            &self.suites,
            self.min_security == Security::Seal,
            self.post_quantum_integrity,
        )
        .map_err(ChannelError::Incompatible)?;
        match self.suite {
            Some(suite) if self.suites.contains(suite) => Ok(suite),
            Some(suite) => Err(ChannelError::Incompatible(format!(
                "this client chose the suite {suite}, which its allowed suites {} leave out",
                self.suites
            ))),
            None => Ok(self.suites.best()),
        }
    }
}

/// A sealed request to send on the request key, and its id.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Outbound {
    /// The request's id.
    pub request_id: u64,
    /// The sealed message.
    pub message: Vec<u8>,
}

/// What a reply was ([`ChannelClient::open`]).
#[derive(Debug, PartialEq)]
pub enum Incoming {
    /// The hello was answered: the connection is open.
    Welcome {
        /// The connection's generation.
        generation: u32,
    },
    /// An answer to a call, or its refusal (always the last).
    Reply {
        /// The request.
        request_id: u64,
        /// The answer's place among the request's answers.
        index: u32,
        /// The request's final reply: it is no longer in flight.
        last: bool,
        /// The answer, or the refusal.
        result: Result<Answer, CtlError>,
    },
    /// The last part of an answer to a call: the answer, still to be read.
    Joined {
        /// The request.
        request_id: u64,
        /// The part's place among the request's answers.
        index: u32,
        /// The request's final reply: it is no longer in flight.
        last: bool,
        /// The answer.
        answer: Joined,
    },
    /// A part of an answer to a call, with more of it to come.
    Part {
        /// The request.
        request_id: u64,
        /// The part's place among the request's answers.
        index: u32,
    },
    /// The server is still working on the request.
    Working {
        /// The request.
        request_id: u64,
    },
    /// A keep-alive or a cancel was answered.
    Ack {
        /// The request.
        request_id: u64,
        /// `Ok`, or the refusal.
        result: Result<(), CtlError>,
    },
    /// An answer already taken, sent again to a retry.
    Duplicate {
        /// The request.
        request_id: u64,
        /// The answer's place.
        index: u32,
    },
    /// A reply to no request in flight: late, cancelled or forgotten.
    Stray {
        /// The request.
        request_id: u64,
    },
}

/// A request with its id and sequence number taken, not sealed yet
/// ([`ChannelClient::prepare_request`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Prepared {
    /// The request's id.
    pub request_id: u64,
    /// The request, to seal.
    pub message: Outgoing,
    counted: usize,
}

impl Prepared {
    /// The bytes it counts against the connection's
    /// [`max_message_bytes`](crate::wire::channel::ChannelLimits::max_message_bytes):
    /// [`call_len`](super::call_len) of its operation.
    pub fn counted_len(&self) -> usize {
        self.counted
    }
}

/// A reply on its way in ([`ChannelClient::inbound`]): [`open`](Self::open) it outside the
/// client's lock, then hand it to [`ChannelClient::take`].
pub struct InboundReply {
    step: ReplyStep,
}

enum ReplyStep {
    Failed(ChannelError),
    Opening {
        msg: Vec<u8>,
        opening: Opening,
        keyexpr: Arc<str>,
    },
    OpeningReceived {
        msg: Box<dyn Received>,
        opening: Opening,
        keyexpr: Arc<str>,
    },
    Opened {
        header: Header,
        reply: Result<(ChannelReply, Option<Data>), WireError>,
    },
}

impl core::fmt::Debug for InboundReply {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let step = match &self.step {
            ReplyStep::Failed(_) => "failed",
            ReplyStep::Opening { .. } | ReplyStep::OpeningReceived { .. } => "opening",
            ReplyStep::Opened { .. } => "opened",
        };
        f.debug_struct("InboundReply").field("step", &step).finish()
    }
}

impl InboundReply {
    /// Its kind, once its header was read: each kind is admitted in its own order.
    pub fn kind(&self) -> Option<Kind> {
        match &self.step {
            ReplyStep::Opening { opening, .. } | ReplyStep::OpeningReceived { opening, .. } => {
                Some(opening.header().kind)
            }
            ReplyStep::Opened { header, .. } => Some(header.kind),
            ReplyStep::Failed(_) => None,
        }
    }

    /// Verifies (and decrypts) the reply and decodes it: the pass over its whole body, which
    /// needs no access to the client.
    #[must_use]
    pub fn open(self) -> Self {
        let (mut msg, opening, keyexpr) = match self.step {
            ReplyStep::Opening {
                msg,
                opening,
                keyexpr,
            } => (msg, opening, keyexpr),
            ReplyStep::OpeningReceived {
                msg,
                opening,
                keyexpr,
            } => return Self::open_received(msg, &opening, &keyexpr),
            step => return Self { step },
        };
        let step = match opening.finish(&keyexpr, &mut msg) {
            Ok(opened) => {
                let header = opened.header;
                let len = msg.len();
                let body = Bytes::from(msg).slice(HEADER_LEN..len - TAG_LEN);
                ReplyStep::Opened {
                    header,
                    reply: codec::decode_channel_reply(body).map(|reply| (reply, None)),
                }
            }
            Err(err) => ReplyStep::Failed(err.into()),
        };
        Self { step }
    }

    fn open_received(msg: Box<dyn Received>, opening: &Opening, keyexpr: &str) -> Self {
        let header = *opening.header();
        let opened = read(msg.as_ref(), |msg| {
            Ok(match opening.finish_segments(keyexpr, msg)? {
                Body::Clear(body) => (codec::decode_channel_reply_in_place(body), None),
                Body::Decrypted(body) => {
                    let reply = codec::decode_channel_reply_in_place(body.clone());
                    (reply, Some(body))
                }
            })
        });
        let step = match opened.unwrap_or(Err(OpenError::Truncated)) {
            Ok((reply, body)) => ReplyStep::Opened {
                header,
                reply: reply.map(|(reply, at)| {
                    let part = matches!(reply.result, Ok(Some(ChannelBody::Part(_))));
                    let data = part.then(|| match body {
                        Some(body) => Data::Own(body.slice(at)),
                        None => Data::arrived(msg, HEADER_LEN + at.start..HEADER_LEN + at.end),
                    });
                    (reply, data)
                }),
            },
            Err(err) => ReplyStep::Failed(err.into()),
        };
        Self { step }
    }
}

/// What is due ([`ChannelClient::poll`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Poll {
    /// A keep-alive to send: nothing was sent for a quarter of the idle timeout.
    pub keep_alive: Option<Outbound>,
    /// When the connection fell silent: every request that was in flight, all failed together.
    pub timed_out: Vec<u64>,
    /// The connection fell silent at this poll: nothing authenticated came from the server for
    /// the idle timeout (no answer, working notice or acknowledgement). It is closed.
    pub silent: bool,
    /// The close to send, best effort, when the connection fell silent: a server that is alive
    /// but unheard frees it.
    pub close: Option<Outbound>,
    /// Requests past their deadline ([`ChannelClient::set_deadline`]), no longer in flight.
    pub expired: Vec<Expired>,
}

/// A request past its deadline, and the cancel to send for it, best effort.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Expired {
    /// The request.
    pub request_id: u64,
    /// Its cancel, unless it could not be sealed.
    pub cancel: Option<Outbound>,
}

/// A pair handshake in progress: msg 1 sent, the reply awaited.
pub struct ClientHandshake {
    initiator: IkInitiator,
    config: ClientConfig,
    suite: Suite,
}

impl core::fmt::Debug for ClientHandshake {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ClientHandshake")
            .field("config", &self.config)
            .field("suite", &self.suite)
            .finish_non_exhaustive()
    }
}

impl ClientHandshake {
    /// Starts a handshake as `local` with the server whose static key is `server_static`: the
    /// state and the `HandshakeRequest` to send on `hs`.
    ///
    /// # Errors
    /// [`ChannelError::Handshake`] if `rng` failed, [`ChannelError::TooLong`] for a name over
    /// 65,535 bytes, [`ChannelError::Incompatible`] for a chosen suite outside its allow-list.
    pub fn start(
        rng: &mut dyn Rng,
        local: &StaticKeypair,
        server_static: &[u8; 32],
        config: ClientConfig,
    ) -> Result<(Self, Vec<u8>), ChannelError> {
        let suite = config.chosen()?;
        let offer = config.suites.ids();
        let prologue = config.address.prologue(&config.name, suite.id(), &offer)?;
        let (initiator, noise) =
            IkInitiator::start_suite(suite, rng, local, server_static, &prologue)?;
        let request = codec::encode_channel_handshake(&ChannelHandshake {
            client: config.name.clone(),
            noise,
            profile: Profile::Pair,
            pair_revision: PAIR_REVISION,
            wire_revision: WIRE_REVISION,
            server: Some(config.address.server.clone()),
            suite: suite.id(),
            offered_suites: offer,
        });
        Ok((
            Self {
                initiator,
                config,
                suite,
            },
            request,
        ))
    }

    /// The suite this handshake chose.
    pub fn suite(&self) -> Suite {
        self.suite
    }

    /// The suite to dial again with after `reply`, the server's clear refusal over suites: the
    /// best suite of this client's own offer among those the refusal names, when that is not
    /// the suite just tried. Unauthenticated, so only a reason to dial once more; it never
    /// widens the offer, and the next accept decides.
    pub fn redial_suite(&self, reply: &[u8]) -> Option<Suite> {
        if reply.len() > MAX_HANDSHAKE_REPLY_BYTES {
            return None;
        }
        match codec::decode_handshake_reply(reply) {
            Ok(Err(refusal)) if refusal.status == crate::wire::CtlStatus::Incompatible => {}
            _ => return None,
        }
        let named = codec::decode_handshake_reply_suites(reply);
        suite::best_common(&named, &self.config.suites).filter(|next| *next != self.suite)
    }

    /// Reads the server's `HandshakeReply` at `now_ns` and checks its accept: the connection,
    /// not yet open; send its [`hello`](ChannelClient::hello) next.
    ///
    /// # Errors
    /// [`ChannelError::Refused`] for the server's (unauthenticated) refusal,
    /// [`ChannelError::Handshake`] for a msg 2 that fails to authenticate,
    /// [`ChannelError::Incompatible`] for an accept that fails a check, naming both values,
    /// [`ChannelError::Wire`] for a reply over [`MAX_HANDSHAKE_REPLY_BYTES`] or one that does
    /// not decode.
    pub fn finish(self, reply: &[u8], now_ns: u64) -> Result<ChannelClient, ChannelError> {
        if reply.len() > MAX_HANDSHAKE_REPLY_BYTES {
            return Err(WireError::malformed(
                "handshake reply",
                format!("over {MAX_HANDSHAKE_REPLY_BYTES} bytes"),
            )
            .into());
        }
        let msg2 = codec::decode_handshake_reply(reply)?.map_err(ChannelError::Refused)?;
        let (accept, keys) = self.initiator.finish(&msg2)?;
        let accept = codec::decode_channel_accept(&accept)?;
        let (security, limits) = check(&self.config, &accept)?;
        check_suites(&self.config, self.suite, &accept)?;
        let (up, down) = keys.into_pair_client(accept.up_key_id, accept.down_key_id, security);
        Ok(ChannelClient {
            keyexpr: Arc::from(self.config.address.request_key()),
            hello: ChannelHello {
                supports: self.config.supports.clone(),
                requires: self.config.requires.clone(),
                build: self.config.build.clone(),
                pair_revision: PAIR_REVISION,
            },
            config: self.config,
            suite: self.suite,
            accept,
            limits,
            up,
            down,
            state: State::Joined,
            next_id: 1,
            last_sent_ns: now_ns,
            heard_ns: now_ns,
            replied_ns: now_ns,
            pending: BTreeMap::new(),
        })
    }
}

fn check(
    config: &ClientConfig,
    accept: &ChannelAccept,
) -> Result<(Security, ChannelLimits), ChannelError> {
    let server = &config.address.server;
    let refuse = |why: String| Err(ChannelError::Incompatible(why));
    if accept.profile != Profile::Pair {
        return refuse(format!(
            "{server} accepted profile {:?}; this client dials profile {:?}",
            accept.profile,
            Profile::Pair
        ));
    }
    if let Some(why) =
        pair_revision_mismatch(&server.to_string(), accept.pair_revision, "this build")
    {
        return refuse(why);
    }
    if accept.server_kind != Some(config.address.kind) {
        return refuse(format!(
            "{server} serves {}; this client dialled {}",
            accept
                .server_kind
                .map_or_else(|| "nothing it names".to_string(), |k| k.to_string()),
            config.address.kind
        ));
    }
    let Some(security) = accept.security else {
        return refuse(format!("{server} states no payload level"));
    };
    if !at_least(security, config.min_security) {
        return refuse(format!(
            "{server} offers payload level {}; this client requires at least {}",
            level_name(security),
            level_name(config.min_security)
        ));
    }
    let Some(limits) = accept.limits else {
        return refuse(format!("{server} states no limits"));
    };
    if limits.idle_timeout_ms < MIN_IDLE_TIMEOUT_MS {
        return refuse(format!(
            "{server} states an idle timeout of {} ms; the floor is {MIN_IDLE_TIMEOUT_MS} ms",
            limits.idle_timeout_ms
        ));
    }
    if limits.max_in_flight == 0 {
        return refuse(format!("{server} states no bound on calls in flight"));
    }
    let missing = missing_features(&accept.requires, &config.supports);
    if !missing.is_empty() {
        return refuse(format!(
            "{server} requires {missing:?}; this client supports {:?}",
            config.supports
        ));
    }
    let lacking = missing_features(&config.requires, &accept.supports);
    if !lacking.is_empty() {
        return refuse(format!(
            "this client requires {lacking:?}, which {server} lacks; it supports {:?}",
            accept.supports
        ));
    }
    Ok((security, limits))
}

/// Checks the server's authenticated suites: the suite this client chose must be the best of
/// its offer that the server allows, or an attacker steered the choice.
fn check_suites(
    config: &ClientConfig,
    chosen: Suite,
    accept: &ChannelAccept,
) -> Result<(), ChannelError> {
    let server = &config.address.server;
    if accept.suites.len() > suite::MAX_SUITES {
        return Err(ChannelError::Incompatible(format!(
            "{server} states {} suites; at most {}",
            accept.suites.len(),
            suite::MAX_SUITES
        )));
    }
    if accept.suites.first() == Some(&0) || accept.suites.windows(2).any(|w| w[0] >= w[1]) {
        return Err(ChannelError::Incompatible(format!(
            "{server} states the suites {:?}, which are not ascending, distinct and nonzero",
            accept.suites
        )));
    }
    match suite::best_common(&accept.suites, &config.suites) {
        Some(best) if best == chosen => Ok(()),
        best => Err(ChannelError::Incompatible(format!(
            "this connection ran the suite {chosen}, but {server} allows {} and this client \
             allows {}, so the best both allow is {}: the choice was steered",
            suite::describe_ids(&accept.suites),
            config.suites,
            best.map_or("none", Suite::name)
        ))),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Joined,
    Hello(u64),
    Open,
    Closed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum What {
    Hello,
    KeepAlive,
    Cancel,
    Call,
}

#[derive(Debug)]
struct Pending {
    what: What,
    kind: Kind,
    plain: Plain,
    next_index: u32,
    joining: Option<Joining>,
    deadline_ns: Option<u64>,
}

/// A pair client's connection: see the [module docs](super).
pub struct ChannelClient {
    config: ClientConfig,
    suite: Suite,
    accept: ChannelAccept,
    limits: ChannelLimits,
    keyexpr: Arc<str>,
    hello: ChannelHello,
    up: SealSender,
    down: SealReceiver,
    state: State,
    next_id: u64,
    last_sent_ns: u64,
    heard_ns: u64,
    /// When the last authenticated reply came: link motion holds the connection only so long
    /// past it.
    replied_ns: u64,
    pending: BTreeMap<u64, Pending>,
}

impl core::fmt::Debug for ChannelClient {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ChannelClient")
            .field("server", &self.config.address.server)
            .field("generation", &self.accept.generation)
            .field("state", &self.state)
            .field("in_flight", &self.pending.len())
            .finish_non_exhaustive()
    }
}

impl ChannelClient {
    /// The server's accept.
    pub fn accept(&self) -> &ChannelAccept {
        &self.accept
    }

    /// The crypto suite the handshake ran.
    pub fn suite(&self) -> Suite {
        self.suite
    }

    /// The connection's generation.
    pub fn generation(&self) -> u32 {
        self.accept.generation
    }

    /// The connection's limits.
    pub fn limits(&self) -> ChannelLimits {
        self.limits
    }

    /// The key every request goes to (`l/{name}` or `m/{name}`).
    pub fn request_key(&self) -> &str {
        &self.keyexpr
    }

    /// Whether the server welcomed the connection and it is not closed.
    pub fn is_open(&self) -> bool {
        self.state == State::Open
    }

    /// The ids of the requests in flight.
    pub fn in_flight(&self) -> Vec<u64> {
        self.pending.keys().copied().collect()
    }

    fn idle_ns(&self) -> u64 {
        u64::from(self.limits.idle_timeout_ms) * 1_000_000
    }

    fn keep_alive_ns(&self) -> u64 {
        self.idle_ns() / 4
    }

    fn send(&mut self, op: ChannelOp, now_ns: u64) -> Result<Outbound, ChannelError> {
        let prepared = self.reserve(op, now_ns)?;
        self.sealed(prepared)
    }

    fn sealed(&mut self, prepared: Prepared) -> Result<Outbound, ChannelError> {
        let request_id = prepared.request_id;
        match prepared.message.seal() {
            Ok(message) => Ok(Outbound {
                request_id,
                message,
            }),
            Err(err) => {
                self.pending.remove(&request_id);
                Err(err.into())
            }
        }
    }

    /// Takes the next id and sequence number for `op` and records it in flight.
    fn reserve(&mut self, op: ChannelOp, now_ns: u64) -> Result<Prepared, ChannelError> {
        let what = match &op {
            ChannelOp::Hello(_) => What::Hello,
            ChannelOp::KeepAlive => What::KeepAlive,
            ChannelOp::Cancel(_) => What::Cancel,
            ChannelOp::Close | ChannelOp::Call(_) => What::Call,
        };
        let close = matches!(op, ChannelOp::Close);
        let request_id = self.next_id;
        let kind = request_kind(op.is_call());
        if request_id == u64::MAX {
            return Err(SealError::SeqExhausted(kind).into());
        }
        let request = ChannelRequest::new(request_id, op);
        let plain = Plain::new(codec::ChannelMessage::request(&request));
        let counted = super::counted_len(plain.len(), request_id);
        let sealing = self.up.begin(kind)?;
        let message = Outgoing::new(sealing, &self.keyexpr, plain.clone());
        self.next_id += 1;
        self.last_sent_ns = now_ns;
        if !close {
            self.pending.insert(
                request_id,
                Pending {
                    what,
                    kind,
                    plain,
                    next_index: 0,
                    joining: None,
                    deadline_ns: None,
                },
            );
        }
        Ok(Prepared {
            request_id,
            message,
            counted,
        })
    }

    #[cfg(test)]
    pub(crate) fn hello_mut(&mut self) -> &mut ChannelHello {
        &mut self.hello
    }

    /// The hello that confirms the connection, sent once at `now_ns`.
    ///
    /// # Errors
    /// [`ChannelError::NotOpen`] after the first, [`ChannelError::Closed`] once closed,
    /// [`ChannelError::Seal`].
    pub fn hello(&mut self, now_ns: u64) -> Result<Outbound, ChannelError> {
        match self.state {
            State::Joined => {}
            State::Closed => return Err(ChannelError::Closed),
            State::Hello(_) | State::Open => return Err(ChannelError::NotOpen),
        }
        let out = self.send(ChannelOp::Hello(self.hello.clone()), now_ns)?;
        self.state = State::Hello(out.request_id);
        Ok(out)
    }

    /// Seals `operation` as the next request at `now_ns`.
    ///
    /// # Errors
    /// [`ChannelError::NotOpen`] before the welcome, [`ChannelError::Closed`] once closed,
    /// [`ChannelError::WrongServer`] for an operation the server's kind does not run,
    /// [`ChannelError::Seal`].
    pub fn request(&mut self, operation: Operation, now_ns: u64) -> Result<Outbound, ChannelError> {
        let prepared = self.prepare_request(operation, now_ns)?;
        self.sealed(prepared)
    }

    /// [`request`](Self::request) without the seal: the request is in flight, and its message
    /// is sealed by the caller, outside whatever lock holds this client. If the seal fails,
    /// [`forget`](Self::forget) it.
    ///
    /// # Errors
    /// As [`request`](Self::request).
    pub fn prepare_request(
        &mut self,
        operation: Operation,
        now_ns: u64,
    ) -> Result<Prepared, ChannelError> {
        self.ensure_open()?;
        let kind = self.config.address.kind;
        let runs = match &operation {
            Operation::Env(_) | Operation::EnvDescribe => kind == ServerKind::Env,
            Operation::Model(_) => kind == ServerKind::Model,
        };
        if !runs {
            return Err(ChannelError::WrongServer(kind));
        }
        self.reserve(ChannelOp::Call(operation), now_ns)
    }

    #[cfg(test)]
    pub(super) fn set_next_id(&mut self, id: u64) {
        self.next_id = id;
    }

    /// Seals `request` as it is, bypassing every local check, as another implementation might.
    #[cfg(test)]
    pub(super) fn seal_raw(&mut self, request: &ChannelRequest) -> Vec<u8> {
        let kind = request_kind(request.op.is_call());
        self.seal_bytes(kind, &codec::encode_channel_request(request))
    }

    /// Seals `body` under `kind` as it is.
    #[cfg(test)]
    pub(super) fn seal_bytes(&mut self, kind: Kind, body: &[u8]) -> Vec<u8> {
        self.up.seal(kind, &self.keyexpr, body).expect("seal")
    }

    /// Opens and decodes a reply without looking at what is in flight.
    #[cfg(test)]
    pub(super) fn open_raw(&mut self, mut msg: Vec<u8>) -> crate::wire::channel::ChannelReply {
        let len = msg.len();
        self.down.open(&self.keyexpr, &mut msg).expect("opens");
        codec::decode_channel_reply(Bytes::from(msg).slice(HEADER_LEN..len - TAG_LEN))
            .expect("decodes")
    }

    fn ensure_open(&self) -> Result<(), ChannelError> {
        match self.state {
            State::Open => Ok(()),
            State::Closed => Err(ChannelError::Closed),
            State::Joined | State::Hello(_) => Err(ChannelError::NotOpen),
        }
    }

    /// Seals request `request_id` again at `now_ns`, under the same id and a new sequence
    /// number: the server answers it from its reply window, or attaches to it if it still
    /// runs, and never runs it twice.
    ///
    /// # Errors
    /// [`ChannelError::UnknownRequest`] if it is not in flight, [`ChannelError::Closed`],
    /// [`ChannelError::Seal`].
    pub fn retry(&mut self, request_id: u64, now_ns: u64) -> Result<Vec<u8>, ChannelError> {
        Ok(self.prepare_retry(request_id, now_ns)?.seal()?)
    }

    /// [`retry`](Self::retry) without the seal, which the caller does outside whatever lock
    /// holds this client.
    ///
    /// # Errors
    /// As [`retry`](Self::retry).
    pub fn prepare_retry(
        &mut self,
        request_id: u64,
        now_ns: u64,
    ) -> Result<Outgoing, ChannelError> {
        if self.state == State::Closed {
            return Err(ChannelError::Closed);
        }
        let pending = self
            .pending
            .get_mut(&request_id)
            .ok_or(ChannelError::UnknownRequest(request_id))?;
        let sealing = self.up.begin(pending.kind)?;
        let message = Outgoing::new(sealing, &self.keyexpr, pending.plain.clone());
        self.last_sent_ns = now_ns;
        Ok(message)
    }

    /// Gives call `request_id` a deadline at `deadline_ns`: once [`poll`](Self::poll) passes
    /// it, the call leaves the flight and its cancel is due. Working notices do not hold a call
    /// past its deadline, which is the only bound on a handler that hangs while its server
    /// stays alive.
    ///
    /// # Errors
    /// [`ChannelError::UnknownRequest`] if no call with this id is in flight.
    pub fn set_deadline(&mut self, request_id: u64, deadline_ns: u64) -> Result<(), ChannelError> {
        match self.pending.get_mut(&request_id) {
            Some(pending) if pending.what == What::Call => {
                pending.deadline_ns = Some(deadline_ns);
                Ok(())
            }
            _ => Err(ChannelError::UnknownRequest(request_id)),
        }
    }

    /// Cancels request `request_id` at `now_ns`: it leaves the flight, a late reply to it is
    /// [`Incoming::Stray`], and a retry of it would be `STALE`.
    ///
    /// # Errors
    /// [`ChannelError::UnknownRequest`] if it is not in flight, [`ChannelError::NotOpen`],
    /// [`ChannelError::Closed`], [`ChannelError::Seal`].
    pub fn cancel(&mut self, request_id: u64, now_ns: u64) -> Result<Outbound, ChannelError> {
        self.ensure_open()?;
        if !self.pending.contains_key(&request_id) {
            return Err(ChannelError::UnknownRequest(request_id));
        }
        let out = self.send(ChannelOp::Cancel(request_id), now_ns)?;
        self.pending.remove(&request_id);
        Ok(out)
    }

    /// Stops waiting for request `request_id` without telling the server.
    pub fn forget(&mut self, request_id: u64) {
        self.pending.remove(&request_id);
    }

    /// Closes the connection at `now_ns`: the close to send, best effort. Nothing is in flight
    /// after it.
    ///
    /// # Errors
    /// [`ChannelError::Closed`] once closed, [`ChannelError::Seal`].
    pub fn close(&mut self, now_ns: u64) -> Result<Outbound, ChannelError> {
        if self.state == State::Closed {
            return Err(ChannelError::Closed);
        }
        let out = self.send(ChannelOp::Close, now_ns)?;
        self.state = State::Closed;
        self.pending.clear();
        Ok(out)
    }

    /// Opens a reply received on the request key at `now_ns`, in place.
    ///
    /// # Errors
    /// [`ChannelError::Open`] for a message that fails to open (forged, replayed, another
    /// connection's), [`ChannelError::Wire`] for one that does not decode or came under the
    /// wrong kind, [`ChannelError::Refused`] when the server refused the hello (the connection
    /// is closed then), [`ChannelError::Gap`] for an answer after a lost one,
    /// [`ChannelError::Closed`].
    pub fn open(&mut self, msg: Vec<u8>, now_ns: u64) -> Result<Incoming, ChannelError> {
        let inbound = self.inbound(msg).open();
        self.take(inbound, now_ns)
    }

    /// Starts opening a reply: checks its header and replay window, without a pass over its
    /// body. [`InboundReply::open`] it next, outside whatever lock holds this client.
    pub fn inbound(&self, msg: Vec<u8>) -> InboundReply {
        let step = match self.down.begin(&msg) {
            Ok(opening) => ReplyStep::Opening {
                msg,
                opening,
                keyexpr: self.keyexpr.clone(),
            },
            Err(err) => ReplyStep::Failed(err.into()),
        };
        InboundReply { step }
    }

    /// [`inbound`](Self::inbound) for a reply held in the buffers it arrived in: an
    /// integrity-only one is verified there, and each large slab in it is copied once, into an
    /// aligned buffer of its own, as it is decoded.
    pub fn inbound_received(&self, msg: Box<dyn Received>) -> InboundReply {
        let header =
            read(msg.as_ref(), Header::parse_segments).unwrap_or(Err(OpenError::Truncated));
        let step = match header.and_then(|header| self.down.begin_parsed(header)) {
            Ok(opening) => ReplyStep::OpeningReceived {
                msg,
                opening,
                keyexpr: self.keyexpr.clone(),
            },
            Err(err) => ReplyStep::Failed(err.into()),
        };
        InboundReply { step }
    }

    /// Takes a reply [`inbound`](Self::inbound) gave at `now_ns` (opening it first if it was
    /// not), as [`open`](Self::open) does.
    ///
    /// # Errors
    /// As [`open`](Self::open).
    pub fn take(&mut self, inbound: InboundReply, now_ns: u64) -> Result<Incoming, ChannelError> {
        if self.state == State::Closed {
            return Err(ChannelError::Closed);
        }
        let (header, reply) = match inbound.open().step {
            ReplyStep::Opened { header, reply } => (header, reply),
            ReplyStep::Failed(err) => return Err(err),
            ReplyStep::Opening { .. } | ReplyStep::OpeningReceived { .. } => {
                return Err(OpenError::Auth.into());
            }
        };
        self.down.commit(&header)?;
        self.heard_ns = self.heard_ns.max(now_ns);
        self.replied_ns = self.replied_ns.max(now_ns);
        let (reply, data) = reply?;
        let kind = header.kind;
        if reply_kind(reply.is_answer()) != kind {
            return Err(WireError::malformed("channel reply", "under the wrong kind").into());
        }
        let request_id = reply.request_id;
        let server = self.config.address.kind;
        let generation = self.accept.generation;
        let Some(pending) = self.pending.get_mut(&request_id) else {
            return Ok(Incoming::Stray { request_id });
        };
        match pending.what {
            What::Hello => {
                let welcome = match reply.result {
                    Ok(Some(ChannelBody::Welcome(got))) if got == generation && reply.last => {
                        Ok(got)
                    }
                    Err(err) => Err(err),
                    Ok(Some(ChannelBody::Working)) | Ok(Some(ChannelBody::Welcome(_)))
                        if !reply.last =>
                    {
                        return Err(malformed("an interim reply to a hello").into());
                    }
                    _ => {
                        self.pending.remove(&request_id);
                        self.state = State::Closed;
                        return Err(malformed(
                            "a hello answered without this connection's welcome",
                        )
                        .into());
                    }
                };
                self.pending.remove(&request_id);
                match welcome {
                    Ok(generation) => {
                        self.state = State::Open;
                        Ok(Incoming::Welcome { generation })
                    }
                    Err(err) => {
                        self.state = State::Closed;
                        Err(ChannelError::Refused(err))
                    }
                }
            }
            What::KeepAlive | What::Cancel => {
                let result = match reply.result {
                    Ok(None) => Ok(()),
                    Err(err) => Err(err),
                    Ok(Some(_)) => return Err(malformed("a body on an acknowledgement").into()),
                };
                if !reply.last {
                    return Err(malformed("an acknowledgement that is not the last reply").into());
                }
                self.pending.remove(&request_id);
                Ok(Incoming::Ack { request_id, result })
            }
            What::Call => {
                let (index, last) = (reply.index, reply.last);
                let body = match reply.result {
                    Ok(Some(ChannelBody::Working)) => {
                        if last {
                            return Err(malformed("a working notice as the last reply").into());
                        }
                        return Ok(Incoming::Working { request_id });
                    }
                    Ok(Some(body @ (ChannelBody::Answer(_) | ChannelBody::Part(_)))) => {
                        if !last && index == u32::MAX {
                            return Err(malformed("an answer past the last index").into());
                        }
                        Ok(body)
                    }
                    Err(err) => Err(err),
                    Ok(None | Some(ChannelBody::Welcome(_))) => {
                        return Err(malformed("a call answered with no answer").into());
                    }
                };
                if index > pending.next_index {
                    return Err(ChannelError::Gap {
                        request_id,
                        expected: pending.next_index,
                        got: index,
                    });
                }
                if body.is_ok() && index < pending.next_index {
                    return Ok(Incoming::Duplicate { request_id, index });
                }
                let incoming = match body {
                    Ok(ChannelBody::Part(part)) => {
                        if last && part.more {
                            return Err(malformed("a last part with more to come").into());
                        }
                        let data = data.unwrap_or(Data::Own(part.data.clone()));
                        match Joining::take(&mut pending.joining, &part, data, server)? {
                            None => Incoming::Part { request_id, index },
                            Some(answer) => Incoming::Joined {
                                request_id,
                                index,
                                last,
                                answer,
                            },
                        }
                    }
                    Ok(ChannelBody::Answer(answer)) => {
                        fits(&answer, server)?;
                        if pending.joining.is_some() {
                            return Err(malformed("an answer between another's parts").into());
                        }
                        Incoming::Reply {
                            request_id,
                            index,
                            last,
                            result: Ok(answer),
                        }
                    }
                    Err(refusal) => {
                        self.pending.remove(&request_id);
                        return Ok(Incoming::Reply {
                            request_id,
                            index,
                            last: true,
                            result: Err(refusal),
                        });
                    }
                    Ok(_) => return Err(malformed("a call answered with no answer").into()),
                };
                if last {
                    self.pending.remove(&request_id);
                } else {
                    pending.next_index += 1;
                }
                Ok(incoming)
            }
        }
    }

    /// What is due at `now_ns`, on an open connection: when nothing authenticated came from
    /// the server for the idle timeout, the connection falls silent (every request in flight
    /// fails, it closes, and a close is due); otherwise the calls past their deadline, each with
    /// its cancel, and a keep-alive when nothing was sent for a quarter of the idle timeout.
    ///
    /// # Errors
    /// [`ChannelError::Seal`] if the keep-alive cannot be sealed.
    pub fn poll(&mut self, now_ns: u64) -> Result<Poll, ChannelError> {
        let mut poll = Poll::default();
        if self.state != State::Open {
            return Ok(poll);
        }
        if now_ns.saturating_sub(self.heard_ns) >= self.idle_ns() {
            poll.silent = true;
            poll.timed_out = self.in_flight();
            poll.close = self.close(now_ns).ok();
            self.state = State::Closed;
            self.pending.clear();
            return Ok(poll);
        }
        let due: Vec<u64> = self
            .pending
            .iter()
            .filter(|(_, p)| p.deadline_ns.is_some_and(|at| at <= now_ns))
            .map(|(id, _)| *id)
            .collect();
        for request_id in due {
            let cancel = self.cancel(request_id, now_ns).ok();
            self.pending.remove(&request_id);
            poll.expired.push(Expired { request_id, cancel });
        }
        if now_ns.saturating_sub(self.last_sent_ns) >= self.keep_alive_ns() {
            poll.keep_alive = Some(self.send(ChannelOp::KeepAlive, now_ns)?);
        }
        Ok(poll)
    }

    /// The transport saw the server's link move bytes at `at_ns` while no reply could arrive
    /// yet (a large request or answer holding the rest back): the connection falls silent the
    /// idle timeout after that at the earliest, as after an authenticated reply. Motion counts
    /// only up to `hold_ns` after the last authenticated reply, so a server whose link moves but
    /// which answers nothing still falls silent `hold_ns` plus the idle timeout after it.
    pub fn peer_active(&mut self, at_ns: u64, hold_ns: u64) {
        if self.state == State::Open {
            let at = at_ns.min(self.replied_ns.saturating_add(hold_ns));
            self.heard_ns = self.heard_ns.max(at);
        }
    }

    /// When [`poll`](Self::poll) next has work: a keep-alive, the connection falling silent or
    /// a call's deadline. A time past `u64::MAX` never falls due.
    pub fn next_deadline(&self) -> Option<u64> {
        if self.state != State::Open {
            return None;
        }
        let keep_alive = self.last_sent_ns.checked_add(self.keep_alive_ns());
        let silent = self.heard_ns.checked_add(self.idle_ns());
        let deadlines = self.pending.values().filter_map(|p| p.deadline_ns);
        keep_alive.into_iter().chain(silent).chain(deadlines).min()
    }
}
