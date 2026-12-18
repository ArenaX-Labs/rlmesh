//! The pair channel's handshake fields, requests and replies.

use super::convert::{clock_mode_from_pb, clock_mode_to_pb};
use super::ctl::{status_from_pb, status_to_pb};
use super::lockstep::{
    lockstep_request_from_pb, lockstep_request_to_pb, lockstep_response_from_pb,
    lockstep_response_to_pb,
};
use super::model::{
    model_reply_from_pb, model_reply_to_pb, model_request_from_pb, model_request_to_pb,
};
use super::part::{part_from_pb, part_to_pb};
use super::pb;
use super::state::{participant_from_pb, participant_to_pb};
use crate::prelude::*;

use bytes::{Buf, Bytes};
use prost::Message as _;

use crate::segments::{SHARED_MIN, Segments};
use alloc::sync::Arc;

use crate::crypto::Security;
use crate::wire::channel::{
    Answer, ChannelAccept, ChannelBody, ChannelHandshake, ChannelHello, ChannelLimits, ChannelOp,
    ChannelReply, ChannelRequest, Operation, Profile, ServerKind,
};
use crate::wire::error::WireError;
use crate::wire::ids::ParticipantId;
use crate::wire::lockstep::LockstepDescription;

fn profile_to_pb(profile: Profile) -> pb::Profile {
    match profile {
        Profile::Unspecified => pb::Profile::Unspecified,
        Profile::Session => pb::Profile::Session,
        Profile::Pair => pb::Profile::Pair,
    }
}

fn profile_from_pb(message: &'static str, raw: i32) -> Result<Profile, WireError> {
    match pb::Profile::try_from(raw) {
        Ok(pb::Profile::Unspecified) => Ok(Profile::Unspecified),
        Ok(pb::Profile::Session) => Ok(Profile::Session),
        Ok(pb::Profile::Pair) => Ok(Profile::Pair),
        Err(_) => Err(WireError::malformed(
            message,
            format!("unknown profile {raw}"),
        )),
    }
}

fn kind_to_pb(kind: Option<ServerKind>) -> pb::ServerKind {
    match kind {
        None => pb::ServerKind::Unspecified,
        Some(ServerKind::Env) => pb::ServerKind::Env,
        Some(ServerKind::Model) => pb::ServerKind::Model,
    }
}

fn kind_from_pb(raw: i32) -> Result<Option<ServerKind>, WireError> {
    match pb::ServerKind::try_from(raw) {
        Ok(pb::ServerKind::Unspecified) => Ok(None),
        Ok(pb::ServerKind::Env) => Ok(Some(ServerKind::Env)),
        Ok(pb::ServerKind::Model) => Ok(Some(ServerKind::Model)),
        Err(_) => Err(WireError::malformed(
            "handshake accept",
            format!("unknown server kind {raw}"),
        )),
    }
}

fn security_to_pb(security: Option<Security>) -> pb::Security {
    match security {
        None => pb::Security::Unspecified,
        Some(Security::Mac) => pb::Security::Mac,
        Some(Security::Seal) => pb::Security::Seal,
    }
}

fn security_from_pb(raw: i32) -> Result<Option<Security>, WireError> {
    match pb::Security::try_from(raw) {
        Ok(pb::Security::Unspecified) => Ok(None),
        Ok(pb::Security::Mac) => Ok(Some(Security::Mac)),
        Ok(pb::Security::Seal) => Ok(Some(Security::Seal)),
        Err(_) => Err(WireError::malformed(
            "handshake accept",
            format!("unknown security {raw}"),
        )),
    }
}

fn description_to_pb(d: &LockstepDescription) -> pb::LockstepDescription {
    pb::LockstepDescription {
        parts: d.parts.iter().map(part_to_pb).collect(),
        spec_version: d.spec_version,
        clocks: d
            .clocks
            .iter()
            .map(|c| clock_mode_to_pb(*c) as i32)
            .collect(),
        chunk_ticks: d.chunk_ticks,
        tick_hz: d.tick_hz,
        lanes: d.lanes,
        participant: d.participant.as_ref().map(participant_to_pb),
    }
}

pub(super) fn description_from_pb(
    d: pb::LockstepDescription,
) -> Result<LockstepDescription, WireError> {
    Ok(LockstepDescription {
        parts: d
            .parts
            .into_iter()
            .map(part_from_pb)
            .collect::<Result<_, _>>()?,
        spec_version: d.spec_version,
        clocks: d
            .clocks
            .into_iter()
            .filter(|&raw| raw != pb::ClockMode::Unspecified as i32)
            .filter_map(|raw| clock_mode_from_pb(raw).ok())
            .collect(),
        chunk_ticks: d.chunk_ticks,
        tick_hz: d.tick_hz,
        lanes: d.lanes,
        participant: d.participant.map(participant_from_pb).transpose()?,
    })
}

/// Encodes msg 1 of a pair handshake.
pub fn encode_channel_handshake(request: &ChannelHandshake) -> Vec<u8> {
    pb::HandshakeRequest {
        participant: request.client.to_string(),
        noise: Bytes::copy_from_slice(&request.noise),
        wire_revision: request.wire_revision,
        profile: profile_to_pb(request.profile) as i32,
        pair_revision: request.pair_revision,
        server: request
            .server
            .as_ref()
            .map(ToString::to_string)
            .unwrap_or_default(),
        suite: request.suite,
        offered_suites: request.offered_suites.clone(),
    }
    .encode_to_vec()
}

/// Decodes msg 1 of a pair handshake.
///
/// # Errors
/// [`WireError`] for bytes that are not one, an invalid client name or an unknown profile.
pub fn decode_channel_handshake(buf: &[u8]) -> Result<ChannelHandshake, WireError> {
    super::bound::check(buf, &super::bound::HANDSHAKE_REQUEST)?;
    let request = pb::HandshakeRequest::decode(buf)?;
    let client = ParticipantId::new(request.participant)
        .map_err(|_| WireError::malformed("handshake request", "the client name is not an id"))?;
    let server = (!request.server.is_empty())
        .then(|| ParticipantId::new(request.server))
        .transpose()
        .map_err(|_| WireError::malformed("handshake request", "the server name is not an id"))?;
    Ok(ChannelHandshake {
        client,
        noise: request.noise.to_vec(),
        profile: profile_from_pb("handshake request", request.profile)?,
        pair_revision: request.pair_revision,
        wire_revision: request.wire_revision,
        server,
        suite: request.suite,
        offered_suites: request.offered_suites,
    })
}

/// Encodes a pair server's accept (msg 2's payload).
pub fn encode_channel_accept(accept: &ChannelAccept) -> Vec<u8> {
    pb::HandshakeAccept {
        generation: accept.generation,
        up_key_id: accept.up_key_id,
        down_key_id: accept.down_key_id,
        wire_revision: accept.wire_revision,
        profile: profile_to_pb(accept.profile) as i32,
        server_kind: kind_to_pb(accept.server_kind) as i32,
        security: security_to_pb(accept.security) as i32,
        limits: accept.limits.map(|l| pb::ChannelLimits {
            max_message_bytes: l.max_message_bytes,
            idle_timeout_ms: l.idle_timeout_ms,
            reply_window: l.reply_window,
            max_in_flight: l.max_in_flight,
        }),
        supports: accept.supports.clone(),
        requires: accept.requires.clone(),
        pair_revision: accept.pair_revision,
        suites: accept.suites.clone(),
        ..pb::HandshakeAccept::default()
    }
    .encode_to_vec()
}

/// Decodes a pair server's accept (msg 2's payload). The session's fields are ignored.
///
/// # Errors
/// [`WireError`] for bytes that are not one, or an unknown profile, server kind or level.
pub fn decode_channel_accept(buf: &[u8]) -> Result<ChannelAccept, WireError> {
    super::bound::check(buf, &super::bound::HANDSHAKE_ACCEPT)?;
    let accept = pb::HandshakeAccept::decode(buf)?;
    Ok(ChannelAccept {
        profile: profile_from_pb("handshake accept", accept.profile)?,
        server_kind: kind_from_pb(accept.server_kind)?,
        generation: accept.generation,
        up_key_id: accept.up_key_id,
        down_key_id: accept.down_key_id,
        security: security_from_pb(accept.security)?,
        limits: accept.limits.map(|l| ChannelLimits {
            max_message_bytes: l.max_message_bytes,
            idle_timeout_ms: l.idle_timeout_ms,
            reply_window: l.reply_window,
            max_in_flight: l.max_in_flight,
        }),
        supports: accept.supports,
        requires: accept.requires,
        pair_revision: accept.pair_revision,
        wire_revision: accept.wire_revision,
        suites: accept.suites,
    })
}

/// Encodes a pair request.
pub fn encode_channel_request(request: &ChannelRequest) -> Vec<u8> {
    channel_request_to_pb(request).encode_to_vec()
}

/// A pair request or reply in its wire form, encoded on demand as often as it is sent: each
/// large slab in it stays shared with whoever built it, and a clone shares all of it.
#[derive(Clone, Debug, PartialEq)]
pub struct ChannelMessage(Message);

#[derive(Clone, Debug, PartialEq)]
enum Message {
    Request(Arc<pb::ChannelRequest>),
    Reply(Arc<pb::ChannelReply>),
}

/// A pair message to keep: encoded, in a buffer of exactly its size, or in its wire form.
#[derive(Clone, Debug, PartialEq)]
pub enum ChannelWire {
    /// The encoded message.
    Encoded(Vec<u8>),
    /// The message in its wire form.
    Message(ChannelMessage),
}

impl ChannelMessage {
    /// `request` in its wire form.
    pub fn request(request: &ChannelRequest) -> ChannelWire {
        ChannelWire::Message(Self(Message::Request(Arc::new(channel_request_to_pb(
            request,
        )))))
    }

    /// `reply`, encoded when under [`SHARED_MIN`] bytes (it can share no slab), else in its
    /// wire form.
    pub fn reply(reply: &ChannelReply) -> ChannelWire {
        let pb = channel_reply_to_pb(reply);
        if pb.encoded_len() < SHARED_MIN {
            return ChannelWire::Encoded(pb.encode_to_vec());
        }
        ChannelWire::Message(Self(Message::Reply(Arc::new(pb))))
    }

    /// Its encoded length.
    pub fn encoded_len(&self) -> usize {
        match &self.0 {
            Message::Request(request) => request.encoded_len(),
            Message::Reply(reply) => reply.encoded_len(),
        }
    }

    /// Encodes it into `out`, each large slab shared rather than copied.
    pub fn encode_into(&self, out: &mut Segments) {
        match &self.0 {
            Message::Request(request) => request.encode_raw(out),
            Message::Reply(reply) => reply.encode_raw(out),
        }
    }
}

fn channel_request_to_pb(request: &ChannelRequest) -> pb::ChannelRequest {
    use pb::channel_request::Op;
    let op = match &request.op {
        ChannelOp::Hello(hello) => Op::Hello(pb::ChannelHello {
            supports: hello.supports.clone(),
            requires: hello.requires.clone(),
            build: hello.build.clone(),
            pair_revision: hello.pair_revision,
        }),
        ChannelOp::KeepAlive => Op::KeepAlive(pb::ChannelKeepAlive {}),
        ChannelOp::Close => Op::Close(pb::ChannelClose {}),
        ChannelOp::Cancel(request_id) => Op::Cancel(pb::ChannelCancel {
            request_id: *request_id,
        }),
        ChannelOp::Call(Operation::Env(env)) => Op::Env(lockstep_request_to_pb(env)),
        ChannelOp::Call(Operation::EnvDescribe) => Op::Env(pb::LockstepRequest {
            request_id: 0,
            op: Some(pb::lockstep_request::Op::Describe(pb::LockstepDescribe {})),
        }),
        ChannelOp::Call(Operation::Model(model)) => Op::Model(model_request_to_pb(model)),
    };
    pb::ChannelRequest {
        request_id: request.request_id,
        epoch: request.epoch,
        lease_token: request.lease_token,
        sent_ns: request.sent_ns,
        tick: request.tick,
        op: Some(op),
    }
}

/// A pair request's `request_id` (field 1), read without decoding anything else: for a
/// refusal of a body too large to decode.
pub(crate) fn peek_channel_request_id(mut body: &[u8]) -> Option<u64> {
    use prost::encoding::decode_varint;
    while !body.is_empty() {
        let key = decode_varint(&mut body).ok()?;
        let skip = match key & 7 {
            0 => {
                let value = decode_varint(&mut body).ok()?;
                if key >> 3 == 1 {
                    return Some(value);
                }
                0
            }
            1 => 8,
            2 => usize::try_from(decode_varint(&mut body).ok()?).ok()?,
            5 => 4,
            _ => return None,
        };
        body = body.get(skip..)?;
    }
    None
}

/// Decodes a pair request. Slabs slice a `buf` that is [`Bytes`] (no copy).
///
/// # Errors
/// [`WireError`] for bytes that are not one, or one with no operation.
pub fn decode_channel_request(buf: impl Buf) -> Result<ChannelRequest, WireError> {
    use pb::channel_request::Op;
    let r = pb::ChannelRequest::decode(buf)?;
    let op = match r.op {
        Some(Op::Hello(hello)) => ChannelOp::Hello(ChannelHello {
            supports: hello.supports,
            requires: hello.requires,
            build: hello.build,
            pair_revision: hello.pair_revision,
        }),
        Some(Op::KeepAlive(_)) => ChannelOp::KeepAlive,
        Some(Op::Close(_)) => ChannelOp::Close,
        Some(Op::Cancel(cancel)) => ChannelOp::Cancel(cancel.request_id),
        Some(Op::Env(pb::LockstepRequest {
            op: Some(pb::lockstep_request::Op::Describe(_)),
            ..
        })) => ChannelOp::Call(Operation::EnvDescribe),
        Some(Op::Env(env)) => ChannelOp::Call(Operation::Env(lockstep_request_from_pb(env)?)),
        Some(Op::Model(model)) => ChannelOp::Call(Operation::Model(model_request_from_pb(model)?)),
        None => {
            return Err(WireError::malformed(
                "channel request",
                "no operation (a newer request?)",
            ));
        }
    };
    Ok(ChannelRequest {
        request_id: r.request_id,
        epoch: r.epoch,
        lease_token: r.lease_token,
        sent_ns: r.sent_ns,
        tick: r.tick,
        op,
    })
}

/// Encodes one reply to a pair request.
pub fn encode_channel_reply(reply: &ChannelReply) -> Vec<u8> {
    channel_reply_to_pb(reply).encode_to_vec()
}

fn channel_reply_to_pb(reply: &ChannelReply) -> pb::ChannelReply {
    use pb::channel_reply::Body;
    let (status, message, body) = match &reply.result {
        Ok(body) => (
            pb::CtlStatus::Ok,
            String::new(),
            body.as_ref().map(|body| match body {
                ChannelBody::Welcome(generation) => Body::Welcome(pb::ChannelWelcome {
                    generation: *generation,
                }),
                ChannelBody::Working => Body::Working(pb::ChannelWorking {}),
                ChannelBody::Answer(Answer::Env(env)) => Body::Env(lockstep_response_to_pb(env)),
                ChannelBody::Answer(Answer::EnvDescription(description)) => {
                    Body::Env(pb::LockstepResponse {
                        request_id: 0,
                        result: Some(pb::lockstep_response::Result::Description(
                            description_to_pb(description),
                        )),
                    })
                }
                ChannelBody::Answer(Answer::Model(model, timing)) => {
                    Body::Model(model_reply_to_pb(model, timing.as_ref()))
                }
            }),
        ),
        Err(err) => (status_to_pb(err.status), err.message.clone(), None),
    };
    pb::ChannelReply {
        request_id: reply.request_id,
        status: status as i32,
        message,
        index: reply.index,
        last: reply.last,
        sent_ns: reply.sent_ns,
        tick: 0,
        body,
    }
}

/// Decodes one reply to a pair request. Slabs and frames slice a `buf` that is [`Bytes`] (no
/// copy). A refusal's body, if any, is ignored.
///
/// # Errors
/// [`WireError`] for bytes that are not one, or one with no status.
pub fn decode_channel_reply(buf: impl Buf) -> Result<ChannelReply, WireError> {
    use pb::channel_reply::Body;
    let r = pb::ChannelReply::decode(buf)?;
    if r.status == pb::CtlStatus::Unspecified as i32 {
        return Err(WireError::malformed("channel reply", "no status"));
    }
    let result = match status_from_pb(r.status, r.message) {
        Err(err) => Err(err),
        Ok(()) => Ok(match r.body {
            None => None,
            Some(Body::Welcome(welcome)) => Some(ChannelBody::Welcome(welcome.generation)),
            Some(Body::Working(_)) => Some(ChannelBody::Working),
            Some(Body::Env(pb::LockstepResponse {
                result: Some(pb::lockstep_response::Result::Description(description)),
                ..
            })) => Some(ChannelBody::Answer(Answer::EnvDescription(Box::new(
                description_from_pb(description)?,
            )))),
            Some(Body::Env(env)) => Some(ChannelBody::Answer(Answer::Env(
                lockstep_response_from_pb(env)?,
            ))),
            Some(Body::Model(model)) => {
                let (reply, timing) = model_reply_from_pb(model)?;
                Some(ChannelBody::Answer(Answer::Model(Box::new(reply), timing)))
            }
        }),
    };
    Ok(ChannelReply {
        request_id: r.request_id,
        result,
        index: r.index,
        last: r.last,
        sent_ns: r.sent_ns,
    })
}
