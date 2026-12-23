//! The session handshake: request, reply and accept.

use super::convert::{priority_from_pb, priority_to_pb};
use super::ctl::{status_from_pb, status_to_pb};
use super::pb;
use crate::prelude::*;

use bytes::Bytes;
use prost::Message as _;

use crate::wire::authority::{CtlError, CtlStatus, HandshakeAccept, HandshakeRequest};
use crate::wire::datagram::DatagramOffer;
use crate::wire::error::WireError;
use crate::wire::ids::ParticipantId;
use crate::wire::version::names_revision_mismatch;

/// Encodes msg 1 of the handshake.
pub fn encode_handshake_request(request: &HandshakeRequest) -> Vec<u8> {
    pb::HandshakeRequest {
        participant: request.participant.to_string(),
        noise: Bytes::copy_from_slice(&request.noise),
        wire_revision: request.wire_revision,
        profile: 0,
        pair_revision: 0,
        server: String::new(),
        suite: 0,
        offered_suites: Vec::new(),
    }
    .encode_to_vec()
}

/// Decodes msg 1 of the handshake.
pub fn decode_handshake_request(buf: &[u8]) -> Result<HandshakeRequest, WireError> {
    super::bound::check(buf, &super::bound::HANDSHAKE_REQUEST)?;
    let request = pb::HandshakeRequest::decode(buf)?;
    Ok(HandshakeRequest {
        participant: ParticipantId::new(request.participant)?,
        noise: request.noise.to_vec(),
        wire_revision: request.wire_revision,
    })
}

/// Encodes the host's answer to a handshake: msg 2, or a refusal.
pub fn encode_handshake_reply(reply: &Result<Vec<u8>, CtlError>) -> Vec<u8> {
    use pb::handshake_reply::Result as Answer;
    let result = match reply {
        Ok(noise) => Answer::Noise(Bytes::copy_from_slice(noise)),
        Err(err) => Answer::Error(pb::CtlError {
            status: status_to_pb(err.status) as i32,
            message: err.message.clone(),
        }),
    };
    pb::HandshakeReply {
        result: Some(result),
        suites: Vec::new(),
    }
    .encode_to_vec()
}

/// Encodes a pair server's refusal over suites, naming the suites it allows.
pub fn encode_handshake_refusal_with_suites(refusal: &CtlError, suites: &[u32]) -> Vec<u8> {
    let mut reply = pb::HandshakeReply::decode(&encode_handshake_reply(&Err(refusal.clone()))[..])
        .unwrap_or_default();
    reply.suites = suites.to_vec();
    reply.encode_to_vec()
}

/// The suites a refusal names ([`encode_handshake_refusal_with_suites`]): empty for msg 2, a
/// refusal naming none, more than 8, or bytes that are not a reply.
pub fn decode_handshake_reply_suites(buf: &[u8]) -> Vec<u32> {
    if super::bound::check(buf, &super::bound::HANDSHAKE_REPLY).is_err() {
        return Vec::new();
    }
    pb::HandshakeReply::decode(buf).map_or_else(|_| Vec::new(), |reply| reply.suites)
}

/// Decodes the host's answer to a handshake: `Ok(Ok(msg 2))`, or its refusal
/// (`Ok(Err(refusal))`, an unauthenticated hint). A refusal that names a revision mismatch is
/// `Incompatible` whatever status it carries, since a peer on another revision may number
/// statuses otherwise.
pub fn decode_handshake_reply(buf: &[u8]) -> Result<Result<Vec<u8>, CtlError>, WireError> {
    use pb::handshake_reply::Result as Answer;
    super::bound::check(buf, &super::bound::HANDSHAKE_REPLY)?;
    match pb::HandshakeReply::decode(buf)?.result {
        Some(Answer::Noise(noise)) => Ok(Ok(noise.to_vec())),
        Some(Answer::Error(err)) => {
            let mut refusal = status_from_pb(err.status, err.message)
                .err()
                .unwrap_or_else(|| CtlError::new(CtlStatus::InvalidRequest, "a refusal with OK"));
            if names_revision_mismatch(&refusal.message) {
                refusal.status = CtlStatus::Incompatible;
            }
            Ok(Err(refusal))
        }
        None => Err(WireError::malformed("handshake reply", "no result")),
    }
}

/// Encodes msg 2's payload.
pub fn encode_handshake_accept(accept: &HandshakeAccept) -> Vec<u8> {
    pb::HandshakeAccept {
        generation: accept.generation,
        device: accept.device.clone(),
        max_priority: accept.max_priority.map_or(0, |p| priority_to_pb(p) as i32),
        host_sign_key: Bytes::copy_from_slice(&accept.host_sign_key),
        host_instance: accept.host_instance,
        up_key_id: accept.up_key_id,
        down_key_id: accept.down_key_id,
        datagram: accept.datagram.map(|d| pb::DatagramOffer {
            port: u32::from(d.port),
            version: u32::from(d.version),
        }),
        wire_revision: accept.wire_revision,
        ..pb::HandshakeAccept::default()
    }
    .encode_to_vec()
}

/// Decodes msg 2's payload.
pub fn decode_handshake_accept(buf: &[u8]) -> Result<HandshakeAccept, WireError> {
    super::bound::check(buf, &super::bound::HANDSHAKE_ACCEPT)?;
    let accept = pb::HandshakeAccept::decode(buf)?;
    Ok(HandshakeAccept {
        generation: accept.generation,
        device: accept.device,
        max_priority: match accept.max_priority {
            0 => None,
            raw => Some(priority_from_pb(raw)?),
        },
        host_sign_key: accept.host_sign_key[..].try_into().map_err(|_| {
            WireError::malformed("handshake accept", "host_sign_key is not 32 bytes")
        })?,
        host_instance: accept.host_instance,
        up_key_id: accept.up_key_id,
        down_key_id: accept.down_key_id,
        datagram: accept.datagram.and_then(|d| {
            Some(DatagramOffer {
                port: u16::try_from(d.port).ok().filter(|p| *p != 0)?,
                version: u8::try_from(d.version).ok()?,
            })
        }),
        wire_revision: accept.wire_revision,
    })
}
