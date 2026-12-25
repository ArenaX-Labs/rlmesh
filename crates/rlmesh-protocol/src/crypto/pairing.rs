//! Noise XX, then commit-reveal as in Bluetooth numeric comparison: rlmeshd commits to `Nr` before
//! it sees `Ni`, and the laptop draws `Ni` only after it has the commitment. After XX every message
//! is a `Sealed` under the raw split.

use subtle::ConstantTimeEq;
use zeroize::Zeroize;

use super::handshake::HandshakeError;
use super::lp::{hash_labelled, push_lp};
use super::noise::{self, Ephemeral};
use super::sealed::{KindSet, SealReceiver, SealSender, Security};
use super::{Rng, RngError, StaticKeypair};
use crate::prelude::*;

pub const PATTERN: &str = "Noise_XX_25519_ChaChaPoly_BLAKE2s";
pub const PROLOGUE_LABEL: &[u8] = b"rlmesh/v2 pair";
pub const COMMIT_LABEL: &[u8] = b"rlmesh/v2 pair commit";
pub const SAS_LABEL: &[u8] = b"rlmesh/v2 pair sas";
/// Laptop → rlmeshd.
pub const LAPTOP_KEY_ID: u32 = 1;
/// rlmeshd → laptop.
pub const DAEMON_KEY_ID: u32 = 2;
/// `PairNonce` and `PairWait`.
pub const LAPTOP_KINDS: KindSet = KindSet::of_const(&[17, 19]);
/// `PairCommit`, `PairReveal` and `PairResult`.
pub const DAEMON_KINDS: KindSet = KindSet::of_const(&[16, 18, 19]);
/// `e`.
pub const XX1_LEN: usize = 32;
/// `e, ee, s, es` and an empty payload's tag.
pub const XX2_LEN: usize = 32 + 48 + 16;
/// `s, se` and an empty payload's tag.
pub const XX3_LEN: usize = 48 + 16;

/// `lp("rlmesh/v2 pair") ‖ exchange`.
pub fn prologue(exchange: &[u8; 16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(2 + PROLOGUE_LABEL.len() + exchange.len());
    push_lp(&mut out, PROLOGUE_LABEL).unwrap_or_else(|_| unreachable!("a short label"));
    out.extend_from_slice(exchange);
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PairingError {
    #[error(transparent)]
    Handshake(#[from] HandshakeError),
    #[error("the revealed nonce doesn't match the commitment")]
    RevealMismatch,
    /// A second `PairNonce` with a different `Ni` for the same commitment.
    #[error("a different nonce for the same commitment")]
    NonceChanged,
    #[error("the exchange was aborted")]
    Aborted,
    #[error(transparent)]
    Rng(#[from] RngError),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Sas(u32);

impl Sas {
    pub fn value(self) -> u32 {
        self.0
    }
}

impl core::fmt::Display for Sas {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{:06}", self.0)
    }
}

/// `C = BLAKE2s(lp("rlmesh/v2 pair commit") ‖ h ‖ Nr)`.
pub fn commitment(h: &[u8; 32], nr: &[u8; 32]) -> [u8; 32] {
    hash_labelled(COMMIT_LABEL, &[h, nr]).unwrap_or_else(|_| unreachable!("a short label"))
}

/// `SAS = u64_le(first 8 bytes of BLAKE2s(lp("rlmesh/v2 pair sas") ‖ h ‖ Ni ‖ Nr)) mod
/// 10^6`.
pub fn sas(h: &[u8; 32], ni: &[u8; 32], nr: &[u8; 32]) -> Sas {
    let digest =
        hash_labelled(SAS_LABEL, &[h, ni, nr]).unwrap_or_else(|_| unreachable!("a short label"));
    let mut first = [0u8; 8];
    first.copy_from_slice(&digest[..8]);
    Sas((u64::from_le_bytes(first) % 1_000_000) as u32)
}

pub struct PairLink {
    handshake_hash: [u8; 32],
    remote_static: [u8; 32],
    pub sender: SealSender,
    pub receiver: SealReceiver,
}

impl core::fmt::Debug for PairLink {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PairLink")
            .field("handshake_hash", &self.handshake_hash)
            .field("remote_static", &self.remote_static)
            .finish_non_exhaustive()
    }
}

impl PairLink {
    fn new(hs: &mut snow::HandshakeState, laptop: bool) -> Result<Self, HandshakeError> {
        let handshake_hash = noise::hash(hs)?;
        let remote_static = noise::remote_static(hs)?;
        let (up, down) = noise::split(hs);
        let (sender, receiver) = if laptop {
            (
                SealSender::new(LAPTOP_KEY_ID, up, LAPTOP_KINDS, Security::Seal),
                SealReceiver::new(DAEMON_KEY_ID, down, DAEMON_KINDS, Security::Seal),
            )
        } else {
            (
                SealSender::new(DAEMON_KEY_ID, down, DAEMON_KINDS, Security::Seal),
                SealReceiver::new(LAPTOP_KEY_ID, up, LAPTOP_KINDS, Security::Seal),
            )
        };
        Ok(Self {
            handshake_hash,
            remote_static,
            sender,
            receiver,
        })
    }

    pub fn handshake_hash(&self) -> &[u8; 32] {
        &self.handshake_hash
    }

    pub fn remote_static(&self) -> &[u8; 32] {
        &self.remote_static
    }
}

struct Inputs {
    local: StaticKeypair,
    prologue: Vec<u8>,
    ephemeral: Ephemeral,
}

impl Inputs {
    fn new(
        rng: &mut dyn Rng,
        local: &StaticKeypair,
        exchange: &[u8; 16],
    ) -> Result<Box<Self>, HandshakeError> {
        Ok(Box::new(Self {
            local: local.clone(),
            prologue: prologue(exchange),
            ephemeral: Ephemeral::draw(rng)?,
        }))
    }

    fn build(&self, initiator: bool) -> Result<snow::HandshakeState, HandshakeError> {
        let builder = noise::builder(PATTERN, &self.ephemeral)?
            .local_private_key(self.local.private())
            .and_then(|b| b.prologue(&self.prologue));
        let built = if initiator {
            builder.and_then(|b| b.build_initiator())
        } else {
            builder.and_then(|b| b.build_responder())
        };
        built.map_err(|_| HandshakeError::Internal)
    }
}

pub struct PairInitiator {
    inputs: Box<Inputs>,
}

impl core::fmt::Debug for PairInitiator {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PairInitiator").finish_non_exhaustive()
    }
}

impl PairInitiator {
    /// `exchange` is 16 random bytes the laptop drew.
    pub fn start(
        rng: &mut dyn Rng,
        local: &StaticKeypair,
        exchange: &[u8; 16],
    ) -> Result<(Self, Vec<u8>), HandshakeError> {
        let inputs = Inputs::new(rng, local, exchange)?;
        let xx1 = noise::write(&mut inputs.build(true)?, &[], XX1_LEN)?;
        Ok((Self { inputs }, xx1))
    }

    /// Returns the state on error: the real `xx2` can follow a forged one.
    pub fn finish(self, xx2: &[u8]) -> Result<(PairLink, Vec<u8>), (Self, HandshakeError)> {
        match self.try_finish(xx2) {
            Ok(done) => Ok(done),
            Err(e) => Err((self, e)),
        }
    }

    fn try_finish(&self, xx2: &[u8]) -> Result<(PairLink, Vec<u8>), HandshakeError> {
        let mut hs = self.inputs.build(true)?;
        noise::write(&mut hs, &[], XX1_LEN)?;
        noise::read_empty(&mut hs, xx2)?;
        let xx3 = noise::write(&mut hs, &[], XX3_LEN)?;
        Ok((PairLink::new(&mut hs, true)?, xx3))
    }
}

pub struct PairResponder {
    inputs: Box<Inputs>,
    xx1: Vec<u8>,
}

impl core::fmt::Debug for PairResponder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PairResponder").finish_non_exhaustive()
    }
}

impl PairResponder {
    pub fn start(
        rng: &mut dyn Rng,
        local: &StaticKeypair,
        exchange: &[u8; 16],
        xx1: &[u8],
    ) -> Result<(Self, Vec<u8>), HandshakeError> {
        let me = Self {
            inputs: Inputs::new(rng, local, exchange)?,
            xx1: xx1.to_vec(),
        };
        let mut hs = me.inputs.build(false)?;
        noise::read_empty(&mut hs, xx1)?;
        let xx2 = noise::write(&mut hs, &[], XX2_LEN)?;
        Ok((me, xx2))
    }

    /// Returns the state on error: the real `xx3` can follow a forged one.
    pub fn finish(self, xx3: &[u8]) -> Result<PairLink, (Self, HandshakeError)> {
        match self.try_finish(xx3) {
            Ok(link) => Ok(link),
            Err(e) => Err((self, e)),
        }
    }

    fn try_finish(&self, xx3: &[u8]) -> Result<PairLink, HandshakeError> {
        let mut hs = self.inputs.build(false)?;
        noise::read_empty(&mut hs, &self.xx1)?;
        noise::write(&mut hs, &[], XX2_LEN)?;
        noise::read_empty(&mut hs, xx3)?;
        PairLink::new(&mut hs, false)
    }
}

pub struct DaemonCommit {
    h: [u8; 32],
    nr: [u8; 32],
    c: [u8; 32],
    ni: Option<[u8; 32]>,
    aborted: bool,
}

impl core::fmt::Debug for DaemonCommit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DaemonCommit")
            .field("c", &self.c)
            .field("aborted", &self.aborted)
            .finish_non_exhaustive()
    }
}

impl Drop for DaemonCommit {
    fn drop(&mut self) {
        self.nr.zeroize();
    }
}

impl DaemonCommit {
    pub fn new(rng: &mut dyn Rng, h: &[u8; 32]) -> Result<Self, RngError> {
        let mut nr = [0u8; 32];
        rng.fill_bytes(&mut nr)?;
        let c = commitment(h, &nr);
        Ok(Self {
            h: *h,
            nr,
            c,
            ni: None,
            aborted: false,
        })
    }

    pub fn commitment(&self) -> Result<&[u8; 32], PairingError> {
        if self.aborted {
            return Err(PairingError::Aborted);
        }
        Ok(&self.c)
    }

    /// A different `Ni` aborts the exchange for good.
    pub fn reveal(&mut self, ni: &[u8; 32]) -> Result<([u8; 32], Sas), PairingError> {
        if self.aborted {
            return Err(PairingError::Aborted);
        }
        match self.ni {
            Some(seen) if !bool::from(seen.ct_eq(ni)) => {
                self.aborted = true;
                self.nr.zeroize();
                return Err(PairingError::NonceChanged);
            }
            Some(_) => {}
            None => self.ni = Some(*ni),
        }
        Ok((self.nr, sas(&self.h, ni, &self.nr)))
    }
}

#[derive(Debug)]
pub struct LaptopCommit {
    h: [u8; 32],
    c: [u8; 32],
    ni: [u8; 32],
}

impl LaptopCommit {
    pub fn new(rng: &mut dyn Rng, h: &[u8; 32], c: &[u8; 32]) -> Result<Self, RngError> {
        let mut ni = [0u8; 32];
        rng.fill_bytes(&mut ni)?;
        Ok(Self { h: *h, c: *c, ni })
    }

    pub fn nonce(&self) -> &[u8; 32] {
        &self.ni
    }

    /// In constant time.
    pub fn check_reveal(&self, nr: &[u8; 32]) -> Result<Sas, PairingError> {
        if !bool::from(commitment(&self.h, nr).ct_eq(&self.c)) {
            return Err(PairingError::RevealMismatch);
        }
        Ok(sas(&self.h, &self.ni, nr))
    }
}

#[cfg(test)]
mod tests;
