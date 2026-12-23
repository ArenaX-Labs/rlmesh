//! The participant's handshake: `Noise_IK_25519_ChaChaPoly_BLAKE2s`, participant as
//! initiator, host as responder. A pair channel's client and server run the same handshake under
//! the suite they chose ([`Suite`]), their own prologue ([`pair_prologue`]) and kinds
//! ([`PAIR_UP`], [`PAIR_DOWN`]); the robot session always runs the classical suite.

use super::lp::{LpTooLong, push_lp};
use super::noise::{self, Coins};
use super::sealed::{Envelope, KindSet, SealReceiver, SealSender, Security};
use super::suite::Suite;
use super::{Key, Rng, StaticKeypair};
use crate::prelude::*;

/// The classical suite's Noise protocol name, the robot session's.
pub const PATTERN: &str = Suite::Classical.noise();
/// The label the prologue starts with.
pub const PROLOGUE_LABEL: &[u8] = b"rlmesh/v2 handshake";
/// Length of the classical suite's msg 1 (`e, es, s, ss` with an empty payload).
pub const MSG1_LEN: usize = Suite::Classical.msg1_len();
/// The classical suite's msg 2 length over its payload (`e, ee, se` and the payload's tag).
pub const MSG2_OVERHEAD: usize = Suite::Classical.msg2_overhead();

/// The prologue: `lp("rlmesh/v2 handshake") ‖ lp(tenant) ‖ lp(session) ‖ u64 host_instance
/// ‖ lp(participant)`.
///
/// # Errors
/// [`LpTooLong`] if a field is over 65,535 bytes.
pub fn prologue(
    tenant: &str,
    session: &str,
    host_instance: u64,
    participant: &str,
) -> Result<Vec<u8>, LpTooLong> {
    let mut out = Vec::new();
    push_lp(&mut out, PROLOGUE_LABEL)?;
    push_lp(&mut out, tenant.as_bytes())?;
    push_lp(&mut out, session.as_bytes())?;
    out.extend_from_slice(&host_instance.to_le_bytes());
    push_lp(&mut out, participant.as_bytes())?;
    Ok(out)
}

/// The profile field of a pair channel's prologue.
pub const PAIR_PROFILE: &[u8] = b"pair";

/// A pair channel's prologue: `lp("rlmesh/v2 handshake") ‖ lp(tenant) ‖ lp(session) ‖
/// lp("pair") ‖ lp(server) ‖ lp(client) ‖ lp(suite) ‖ lp(offer)`, where `suite` is the chosen
/// suite's id as a `u32` LE (so `lp` of 4 bytes) and `offer` the offered ids, ascending, each a
/// `u32` LE, concatenated (so `lp` of 4 bytes per id).
///
/// # Errors
/// [`LpTooLong`] if a field is over 65,535 bytes.
pub fn pair_prologue(
    tenant: &str,
    session: &str,
    server: &str,
    client: &str,
    suite: u32,
    offer: &[u32],
) -> Result<Vec<u8>, LpTooLong> {
    let mut out = Vec::new();
    push_lp(&mut out, PROLOGUE_LABEL)?;
    push_lp(&mut out, tenant.as_bytes())?;
    push_lp(&mut out, session.as_bytes())?;
    push_lp(&mut out, PAIR_PROFILE)?;
    push_lp(&mut out, server.as_bytes())?;
    push_lp(&mut out, client.as_bytes())?;
    push_lp(&mut out, &suite.to_le_bytes())?;
    let ids: Vec<u8> = offer.iter().flat_map(|id| id.to_le_bytes()).collect();
    push_lp(&mut out, &ids)?;
    Ok(out)
}

/// Why a handshake (IK or pairing XX) failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum HandshakeError {
    /// The caller's RNG failed.
    #[error("the random number generator failed")]
    Rng,
    /// A message failed to authenticate: another prologue, an unexpected static key, or changed
    /// bytes.
    #[error("the handshake message failed to authenticate")]
    Rejected,
    /// A key exchange gave the all-zero result: the other side sent a low-order
    /// (non-contributory) static or ephemeral key.
    #[error("a low-order key in the handshake")]
    LowOrder,
    /// A message of the wrong length.
    #[error("malformed handshake message")]
    Malformed,
    /// A message carried a payload where the pattern's step has none.
    #[error("unexpected handshake payload")]
    UnexpectedPayload,
    /// A payload too long for one Noise message.
    #[error("the handshake payload is too long")]
    PayloadTooLong,
    /// snow failed in a way the inputs can't cause.
    #[error("internal handshake error")]
    Internal,
}

/// The kinds the participant sends under `k_up`: ctl requests, heartbeats, participant
/// reports, history queries and datagram probes.
pub const UP: KindSet = KindSet::of_const(&[1, 3, 5, 15, 21]);
/// The kinds the host sends under `k_down`: ctl replies, heartbeat echoes, key deliveries,
/// history pages and sealed device views.
pub const DOWN: KindSet = KindSet::of_const(&[2, 4, 6, 10, 20]);
/// The kinds a pair client sends under its up key: requests and control requests.
pub const PAIR_UP: KindSet = KindSet::of_const(&[24, 26]);
/// The kinds a pair server sends under its down key: replies and notices.
pub const PAIR_DOWN: KindSet = KindSet::of_const(&[25, 27]);

/// The participant's result of an IK handshake ([`IkInitiator::finish`]): `k_up`, `k_down`
/// and `h`.
///
/// The keys leave only as a sender under `k_up` and a receiver under `k_down`; the host's side
/// is [`HostKeys`], so neither side can make a sender for the other's key.
///
/// ```compile_fail,E0599
/// # fn f(keys: rlmesh_protocol::crypto::handshake::ParticipantKeys) {
/// let _ = keys.into_host(1, 2); // a participant never sends under `k_down`
/// # }
/// ```
#[derive(Debug)]
pub struct ParticipantKeys {
    up: Key,
    down: Key,
    handshake_hash: [u8; 32],
    envelope: Envelope,
}

impl ParticipantKeys {
    /// The handshake hash `h`.
    pub fn handshake_hash(&self) -> &[u8; 32] {
        &self.handshake_hash
    }

    /// A sender under `k_up` and a receiver under `k_down`, with the ids from
    /// `HandshakeAccept`.
    pub fn into_participant(self, up_key_id: u32, down_key_id: u32) -> (SealSender, SealReceiver) {
        (
            SealSender::new(up_key_id, self.up, UP, Security::Seal),
            SealReceiver::new(down_key_id, self.down, DOWN, Security::Seal),
        )
    }

    /// A pair client's sender under the up key and receiver under the down key, with the ids
    /// and the payload level from the server's accept.
    pub fn into_pair_client(
        self,
        up_key_id: u32,
        down_key_id: u32,
        security: Security,
    ) -> (SealSender, SealReceiver) {
        (
            SealSender::with_envelope(up_key_id, self.up, PAIR_UP, security, self.envelope),
            SealReceiver::with_envelope(down_key_id, self.down, PAIR_DOWN, security, self.envelope),
        )
    }
}

/// The host's result of an IK handshake ([`IkResponder::accept`]): the keys leave only as
/// the host's sender (`k_down`) and receiver (`k_up`).
///
/// ```compile_fail,E0599
/// # fn f(keys: rlmesh_protocol::crypto::handshake::HostKeys) {
/// let _ = keys.into_participant(1, 2); // the host never sends under `k_up`
/// # }
/// ```
#[derive(Debug)]
pub struct HostKeys {
    up: Key,
    down: Key,
    handshake_hash: [u8; 32],
    envelope: Envelope,
}

impl HostKeys {
    /// The handshake hash `h`.
    pub fn handshake_hash(&self) -> &[u8; 32] {
        &self.handshake_hash
    }

    /// A sender under `k_down` and a receiver under `k_up`, with the ids the host put in
    /// `HandshakeAccept`.
    pub fn into_host(self, up_key_id: u32, down_key_id: u32) -> (SealSender, SealReceiver) {
        (
            SealSender::new(down_key_id, self.down, DOWN, Security::Seal),
            SealReceiver::new(up_key_id, self.up, UP, Security::Seal),
        )
    }

    /// A pair server's sender under the down key and receiver under the up key, with the ids
    /// and the payload level it put in its accept.
    pub fn into_pair_server(
        self,
        up_key_id: u32,
        down_key_id: u32,
        security: Security,
    ) -> (SealSender, SealReceiver) {
        (
            SealSender::with_envelope(down_key_id, self.down, PAIR_DOWN, security, self.envelope),
            SealReceiver::with_envelope(up_key_id, self.up, PAIR_UP, security, self.envelope),
        )
    }
}

fn split(hs: &mut snow::HandshakeState) -> Result<([u8; 32], Key, Key), HandshakeError> {
    let handshake_hash = noise::hash(hs)?;
    let (up, down) = noise::split(hs);
    Ok((handshake_hash, up, down))
}

/// The participant's side, after sending msg 1.
pub struct IkInitiator {
    hs: Box<snow::HandshakeState>,
    suite: Suite,
}

impl core::fmt::Debug for IkInitiator {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("IkInitiator").finish_non_exhaustive()
    }
}

impl IkInitiator {
    /// Start a handshake with the host whose static key is `host_static`, returning the state
    /// and msg 1.
    ///
    /// # Errors
    /// [`HandshakeError`].
    pub fn start(
        rng: &mut dyn Rng,
        local: &StaticKeypair,
        host_static: &[u8; 32],
        prologue: &[u8],
    ) -> Result<(Self, Vec<u8>), HandshakeError> {
        Self::start_suite(Suite::Classical, rng, local, host_static, prologue)
    }

    /// [`start`](Self::start) under `suite`: msg 1 is [`Suite::msg1_len`] bytes.
    ///
    /// # Errors
    /// [`HandshakeError`].
    pub fn start_suite(
        suite: Suite,
        rng: &mut dyn Rng,
        local: &StaticKeypair,
        host_static: &[u8; 32],
        prologue: &[u8],
    ) -> Result<(Self, Vec<u8>), HandshakeError> {
        let coins = Coins::draw(suite, true, rng)?;
        let mut hs = noise::suite_builder(suite, coins)?
            .local_private_key(local.private())
            .and_then(|b| b.remote_public_key(host_static))
            .and_then(|b| b.prologue(prologue))
            .and_then(|b| b.build_initiator())
            .map_err(|_| HandshakeError::Internal)?;
        let msg1 = noise::write(&mut hs, &[], suite.msg1_len())?;
        if msg1.len() != suite.msg1_len() {
            return Err(HandshakeError::Internal);
        }
        Ok((
            Self {
                hs: Box::new(hs),
                suite,
            },
            msg1,
        ))
    }

    /// Read msg 2: the `HandshakeAccept` bytes and the keys.
    ///
    /// Consumes the state: after a forged or corrupted msg 2 the participant starts a new
    /// handshake.
    ///
    /// # Errors
    /// [`HandshakeError`].
    pub fn finish(mut self, msg2: &[u8]) -> Result<(Vec<u8>, ParticipantKeys), HandshakeError> {
        let accept = noise::read(&mut self.hs, msg2)?;
        let (handshake_hash, up, down) = split(&mut self.hs)?;
        Ok((
            accept,
            ParticipantKeys {
                up,
                down,
                handshake_hash,
                envelope: self.suite.envelope(),
            },
        ))
    }
}

/// The host's side, after reading msg 1: the participant's static key is known and must be
/// checked before [`accept`](Self::accept).
pub struct IkResponder {
    hs: snow::HandshakeState,
    initiator_static: [u8; 32],
    suite: Suite,
}

impl core::fmt::Debug for IkResponder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("IkResponder")
            .field("initiator_static", &self.initiator_static)
            .finish_non_exhaustive()
    }
}

impl IkResponder {
    /// Read msg 1 under `prologue` (built from the request's participant name and the host's
    /// own tenant, session and instance).
    ///
    /// # Errors
    /// [`HandshakeError`]; `UnexpectedPayload` if msg 1 has a payload.
    pub fn read_request(
        rng: &mut dyn Rng,
        local: &StaticKeypair,
        prologue: &[u8],
        msg1: &[u8],
    ) -> Result<Self, HandshakeError> {
        Self::read_request_suite(Suite::Classical, rng, local, prologue, msg1)
    }

    /// [`read_request`](Self::read_request) under `suite`.
    ///
    /// # Errors
    /// [`HandshakeError`]; `UnexpectedPayload` if msg 1 has a payload.
    pub fn read_request_suite(
        suite: Suite,
        rng: &mut dyn Rng,
        local: &StaticKeypair,
        prologue: &[u8],
        msg1: &[u8],
    ) -> Result<Self, HandshakeError> {
        let coins = Coins::draw(suite, false, rng)?;
        let mut hs = noise::suite_builder(suite, coins)?
            .local_private_key(local.private())
            .and_then(|b| b.prologue(prologue))
            .and_then(|b| b.build_responder())
            .map_err(|_| HandshakeError::Internal)?;
        noise::read_empty(&mut hs, msg1)?;
        let initiator_static = noise::remote_static(&hs)?;
        Ok(Self {
            hs,
            initiator_static,
            suite,
        })
    }

    /// The participant's static X25519 key, authenticated by msg 1.
    pub fn initiator_static(&self) -> &[u8; 32] {
        &self.initiator_static
    }

    /// Accept: msg 2 carrying the `HandshakeAccept` bytes, and the keys.
    ///
    /// # Errors
    /// [`HandshakeError`].
    pub fn accept(mut self, accept: &[u8]) -> Result<(Vec<u8>, HostKeys), HandshakeError> {
        let msg2 = noise::write(&mut self.hs, accept, self.suite.msg2_overhead())?;
        let (handshake_hash, up, down) = split(&mut self.hs)?;
        Ok((
            msg2,
            HostKeys {
                up,
                down,
                handshake_hash,
                envelope: self.suite.envelope(),
            },
        ))
    }
}

#[cfg(test)]
mod tests;
