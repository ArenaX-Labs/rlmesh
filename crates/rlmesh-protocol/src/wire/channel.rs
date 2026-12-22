//! The pair channel's messages: one server (an env or a model) and its client, joined by one
//! handshake on `hs` and talking on the server's one request key (`l/{name}` or `m/{name}`).
//!
//! ```text
//! client ──HandshakeRequest{profile: pair}──▶ server     hs, Noise IK msg 1
//! client ◀──HandshakeReply(msg 2: ChannelAccept)── server
//! client ──ChannelRequest{hello}──▶ server               sealed: confirms the connection
//! client ◀──ChannelReply{welcome}── server
//! client ──ChannelRequest{env | model}──▶ server         one or more replies, the last marked
//! ```
//!
//! The state machines are in [`crate::channel`].

#[allow(unused_imports)]
use crate::prelude::*;

use bytes::Bytes;

use crate::crypto::Security;
use crate::wire::authority::CtlError;
use crate::wire::ids::ParticipantId;
use crate::wire::lockstep::{LockstepDescription, LockstepRequest, LockstepResponse};
use crate::wire::model::{ModelReply, ModelRequest};
use crate::wire::timing::EndpointTiming;

/// What a handshake joins.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Profile {
    /// A session handshake from a build that sends no profile.
    Unspecified,
    /// The multi-party session: a host, participants, leases.
    Session,
    /// A pair channel.
    Pair,
}

/// What a pair server serves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ServerKind {
    /// An env: lockstep requests on `l/{name}`.
    Env,
    /// A served model: model requests on `m/{name}`.
    Model,
}

impl core::fmt::Display for ServerKind {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Env => "an env",
            Self::Model => "a model",
        })
    }
}

/// A pair connection's limits, stated by the server in its accept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChannelLimits {
    /// The largest request the server takes, in bytes.
    pub max_message_bytes: u32,
    /// A connection with no authenticated message for this long is closed.
    pub idle_timeout_ms: u32,
    /// Completed requests whose replies the server keeps for a retry.
    pub reply_window: u32,
    /// The most calls the server runs at once on one connection; it refuses more `BUSY`, unrun.
    pub max_in_flight: u32,
}

/// msg 1 of a pair handshake, on `hs` (the `HandshakeRequest` message with the pair's fields).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChannelHandshake {
    /// The client's name, bound by the prologue.
    pub client: ParticipantId,
    /// The Noise message.
    pub noise: Vec<u8>,
    /// The profile the client dials: a hint the prologue binds.
    pub profile: Profile,
    /// The client's [`PAIR_REVISION`](crate::wire::version::PAIR_REVISION).
    pub pair_revision: u32,
    /// The client's [`WIRE_REVISION`](crate::wire::version::WIRE_REVISION), so a session host
    /// dialled by mistake reads one it knows.
    pub wire_revision: u32,
    /// The server the handshake is for (`None`: any). Another pair server in the session refuses
    /// it unrun; the prologue binds the name, so this only routes.
    pub server: Option<ParticipantId>,
    /// The suite id the client chose (0: unset, which a server refuses); the prologue binds it.
    pub suite: u32,
    /// The client's allowed suite ids, ascending; the prologue binds them.
    pub offered_suites: Vec<u32>,
}

/// msg 2's payload in a pair handshake (the `HandshakeAccept` message with the pair's fields),
/// authenticated by the handshake.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChannelAccept {
    /// The profile accepted.
    pub profile: Profile,
    /// What the server serves (`None`: unset).
    pub server_kind: Option<ServerKind>,
    /// The connection's generation, rising per server.
    pub generation: u32,
    /// The id of the up key (client to server).
    pub up_key_id: u32,
    /// The id of the down key (server to client).
    pub down_key_id: u32,
    /// The level of requests and answers (`None`: unset); control messages are always
    /// encrypted.
    pub security: Option<Security>,
    /// The connection's limits (`None`: unset).
    pub limits: Option<ChannelLimits>,
    /// Features the server implements.
    pub supports: Vec<String>,
    /// Features the client must implement.
    pub requires: Vec<String>,
    /// The server's [`PAIR_REVISION`](crate::wire::version::PAIR_REVISION).
    pub pair_revision: u32,
    /// The server's [`WIRE_REVISION`](crate::wire::version::WIRE_REVISION).
    pub wire_revision: u32,
    /// The suite ids the server allows, ascending.
    pub suites: Vec<u32>,
}

/// The client's first request on a connection.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ChannelHello {
    /// Features the client implements.
    pub supports: Vec<String>,
    /// Features the server must implement.
    pub requires: Vec<String>,
    /// The client's build, for the server's logs.
    pub build: String,
    /// The client's [`PAIR_REVISION`](crate::wire::version::PAIR_REVISION), authenticated.
    pub pair_revision: u32,
}

/// What a server is asked to run: an env's or a model's operation.
#[derive(Clone, Debug, PartialEq)]
pub enum Operation {
    /// An env operation (env servers only). Its own `request_id`, epoch and lease token are
    /// unused in a pair.
    Env(LockstepRequest),
    /// A model operation (model servers only).
    Model(ModelRequest),
    /// What the env is (env servers only): answered with [`Answer::EnvDescription`]. On the wire
    /// it is a `LockstepRequest` whose operation is a describe.
    EnvDescribe,
}

/// What a pair request asks.
#[derive(Clone, Debug, PartialEq)]
pub enum ChannelOp {
    /// The first request of a connection: it confirms the handshake.
    Hello(ChannelHello),
    /// Holds an idle connection open.
    KeepAlive,
    /// Ends the connection.
    Close,
    /// Cancels the request with this id.
    Cancel(u64),
    /// An env or model operation.
    Call(Operation),
}

impl ChannelOp {
    /// Whether it carries an operation (sealed at the connection's level) rather than a
    /// control message (always encrypted).
    pub fn is_call(&self) -> bool {
        matches!(self, Self::Call(_))
    }
}

/// A pair request: client to server, sealed under the up key.
#[derive(Clone, Debug, PartialEq)]
pub struct ChannelRequest {
    /// Chosen by the client, rising per connection; a retry reuses it.
    pub request_id: u64,
    /// The session's epoch; 0 in a pair.
    pub epoch: u64,
    /// The session's lease token; 0 in a pair.
    pub lease_token: u64,
    /// Unused by a pair.
    pub tick: u64,
    /// What it asks.
    pub op: ChannelOp,
}

impl ChannelRequest {
    /// A pair request: the session's fields 0.
    pub fn new(request_id: u64, op: ChannelOp) -> Self {
        Self {
            request_id,
            epoch: 0,
            lease_token: 0,
            tick: 0,
            op,
        }
    }
}

/// An env's or a model's answer.
#[derive(Clone, Debug, PartialEq)]
pub enum Answer {
    /// An env's answer. Its own `request_id` is unused in a pair.
    Env(LockstepResponse),
    /// A model's answer and what the model measured answering.
    Model(Box<ModelReply>, Option<EndpointTiming>),
    /// What the env is, the answer to [`Operation::EnvDescribe`]. On the wire it is a
    /// `LockstepResponse` whose result is a description.
    EnvDescription(Box<LockstepDescription>),
}

/// What a successful pair reply carries.
#[derive(Clone, Debug, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum ChannelBody {
    /// The answer to a hello: the connection's generation.
    Welcome(u32),
    /// Interim: the server is still working on the request.
    Working,
    /// An env's or a model's answer.
    Answer(Answer),
    /// A part of an answer too large for one reply.
    Part(ChannelPart),
}

/// A part of an answer: the parts' `data`, joined in order, is the encoded [`ChannelReply`] that
/// would have carried the answer whole.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ChannelPart {
    /// The next bytes of the answer.
    pub data: Bytes,
    /// Another part of the answer follows.
    pub more: bool,
    /// The whole answer's bytes, on its first part only (0: not the first).
    pub size: u64,
}

/// One reply to a pair request: server to client, sealed under the down key.
#[derive(Clone, Debug, PartialEq)]
pub struct ChannelReply {
    /// The request it answers.
    pub request_id: u64,
    /// What it carries (`Ok(None)`: an empty OK), or the refusal.
    pub result: Result<Option<ChannelBody>, CtlError>,
    /// The answer's place among the request's answers; a working notice carries the index of
    /// the answer still to come.
    pub index: u32,
    /// The request's final reply.
    pub last: bool,
}

impl ChannelReply {
    /// Whether it carries an answer (sealed at the connection's level) rather than a control
    /// message (always encrypted).
    pub fn is_answer(&self) -> bool {
        matches!(
            self.result,
            Ok(Some(ChannelBody::Answer(_) | ChannelBody::Part(_)))
        )
    }
}
