#[allow(unused_imports)]
use crate::prelude::*;

use bytes::Bytes;

use crate::crypto::Security;
use crate::wire::authority::CtlError;
use crate::wire::ids::ParticipantId;
use crate::wire::lockstep::{LockstepDescription, LockstepRequest, LockstepResponse};
use crate::wire::model::{ModelReply, ModelRequest};
use crate::wire::timing::EndpointTiming;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Profile {
    /// A session handshake from a build that sends no profile.
    Unspecified,
    Session,
    Pair,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ServerKind {
    Env,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChannelLimits {
    pub max_message_bytes: u32,
    pub idle_timeout_ms: u32,
    pub reply_window: u32,
    /// It refuses more `BUSY`, unrun.
    pub max_in_flight: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChannelHandshake {
    pub client: ParticipantId,
    pub noise: Vec<u8>,
    /// A hint the prologue binds.
    pub profile: Profile,
    pub pair_revision: u32,
    /// So a session host dialled by mistake reads one it knows.
    pub wire_revision: u32,
    /// `None`: any. The prologue binds the name, so this only routes.
    pub server: Option<ParticipantId>,
    /// 0: unset, which a server refuses.
    pub suite: u32,
    /// Ascending.
    pub offered_suites: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChannelAccept {
    pub profile: Profile,
    /// `None`: unset.
    pub server_kind: Option<ServerKind>,
    /// Rises per server.
    pub generation: u32,
    pub up_key_id: u32,
    pub down_key_id: u32,
    /// `None`: unset.
    pub security: Option<Security>,
    /// `None`: unset.
    pub limits: Option<ChannelLimits>,
    pub supports: Vec<String>,
    pub requires: Vec<String>,
    pub pair_revision: u32,
    pub wire_revision: u32,
    /// Ascending.
    pub suites: Vec<u32>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ChannelHello {
    pub supports: Vec<String>,
    pub requires: Vec<String>,
    /// For the server's logs.
    pub build: String,
    pub pair_revision: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Operation {
    /// Its own `request_id`, epoch and lease token are unused in a pair.
    Env(LockstepRequest),
    Model(ModelRequest),
    /// On the wire a `LockstepRequest` whose operation is a describe.
    EnvDescribe,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ChannelOp {
    /// It confirms the handshake.
    Hello(ChannelHello),
    KeepAlive,
    Close,
    Cancel(u64),
    Call(Operation),
}

impl ChannelOp {
    /// A call is sealed at the connection's level, a control message always encrypted.
    pub fn is_call(&self) -> bool {
        matches!(self, Self::Call(_))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChannelRequest {
    /// Rises per connection; a retry reuses it.
    pub request_id: u64,
    /// This, `lease_token` and `tick` are the session's: 0 in a pair.
    pub epoch: u64,
    pub lease_token: u64,
    pub tick: u64,
    pub op: ChannelOp,
}

impl ChannelRequest {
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

#[derive(Clone, Debug, PartialEq)]
pub enum Answer {
    /// Its own `request_id` is unused in a pair.
    Env(LockstepResponse),
    Model(Box<ModelReply>, Option<EndpointTiming>),
    /// On the wire a `LockstepResponse` whose result is a description.
    EnvDescription(Box<LockstepDescription>),
}

#[derive(Clone, Debug, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum ChannelBody {
    /// The connection's generation.
    Welcome(u32),
    Working,
    Answer(Answer),
    Part(ChannelPart),
}

/// Joined, the parts are the encoded `ChannelReply` that would have carried the answer whole.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ChannelPart {
    pub data: Bytes,
    pub more: bool,
    /// The whole answer's bytes, on its first part only (0: not the first).
    pub size: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChannelReply {
    pub request_id: u64,
    /// `Ok(None)`: an empty OK.
    pub result: Result<Option<ChannelBody>, CtlError>,
    /// A working notice carries the index of the answer still to come.
    pub index: u32,
    pub last: bool,
}

impl ChannelReply {
    /// An answer is sealed at the connection's level, a control message always encrypted.
    pub fn is_answer(&self) -> bool {
        matches!(
            self.result,
            Ok(Some(ChannelBody::Answer(_) | ChannelBody::Part(_)))
        )
    }
}
