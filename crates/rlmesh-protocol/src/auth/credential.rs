use super::local_keypair;
use crate::crypto::StaticKeypair;
use crate::crypto::handshake::{self, HandshakeError, IkInitiator};
use crate::crypto::{Rng, SealReceiver, SealSender, SignedReceiver};
use crate::prelude::*;
use crate::wire::codec;
use crate::wire::version::WIRE_REVISION;
use crate::wire::{HandshakeAccept, HandshakeRequest, ParticipantId};

#[derive(Clone)]
pub struct Credential {
    device: StaticKeypair,
    host_static: [u8; 32],
}

impl core::fmt::Debug for Credential {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Credential")
            .field("device", &self.device)
            .field("host_static", &self.host_static)
            .finish()
    }
}

impl PartialEq for Credential {
    fn eq(&self, other: &Self) -> bool {
        self.device.public() == other.device.public() && self.host_static == other.host_static
    }
}

impl Eq for Credential {}

impl Credential {
    pub fn new(device: StaticKeypair, host_static: [u8; 32]) -> Self {
        Self {
            device,
            host_static,
        }
    }

    pub fn local(secret: &[u8; 32], host_static: [u8; 32]) -> Self {
        Self::new(local_keypair(secret), host_static)
    }

    pub fn device_public(&self) -> &[u8; 32] {
        self.device.public()
    }

    pub fn device(&self) -> &StaticKeypair {
        &self.device
    }

    pub fn host_static(&self) -> &[u8; 32] {
        &self.host_static
    }

    /// A wrong `host_instance`, read from the public `host/state`, only makes the handshake fail.
    pub fn start(
        &self,
        rng: &mut dyn Rng,
        tenant: &str,
        session: &str,
        host_instance: u64,
        participant: &ParticipantId,
    ) -> Result<(IkInitiator, HandshakeRequest), HandshakeError> {
        let prologue = handshake::prologue(tenant, session, host_instance, participant.as_str())
            .map_err(|_| HandshakeError::PayloadTooLong)?;
        let (initiator, noise) =
            IkInitiator::start(rng, &self.device, &self.host_static, &prologue)?;
        Ok((
            initiator,
            HandshakeRequest {
                participant: participant.clone(),
                noise,
                wire_revision: WIRE_REVISION,
            },
        ))
    }
}

#[derive(Debug)]
pub struct Attached {
    pub accept: HandshakeAccept,
    pub up: SealSender,
    pub down: SealReceiver,
    pub host: SignedReceiver,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AuthError {
    #[error(transparent)]
    Handshake(#[from] HandshakeError),
    #[error("malformed handshake accept: {0}")]
    Malformed(String),
}

pub fn finish(initiator: IkInitiator, msg2: &[u8]) -> Result<Attached, AuthError> {
    let (payload, keys) = initiator.finish(msg2)?;
    let accept = codec::decode_handshake_accept(&payload)
        .map_err(|err| AuthError::Malformed(err.to_string()))?;
    let host = SignedReceiver::new(&accept.host_sign_key, accept.host_instance)
        .map_err(|err| AuthError::Malformed(err.to_string()))?;
    let (up, down) = keys.into_participant(accept.up_key_id, accept.down_key_id);
    Ok(Attached {
        accept,
        up,
        down,
        host,
    })
}
