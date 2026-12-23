//! `version` (1) ‖ `kind` ‖ `host_instance` (u64 LE) ‖ `seq` (u64 LE) ‖ body ‖ Ed25519 signature
//! over `lp("rlmesh/v2 signed") ‖ header ‖ lp(key expression) ‖ body`. `seq` is one counter per
//! host instance, across every kind.

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};

use super::lp::{LpTooLong, push_lp};
use crate::prelude::*;

pub const VERSION: u8 = 1;
pub const HEADER_LEN: usize = 18;
pub const SIGNATURE_LEN: usize = 64;
pub const LABEL: &[u8] = b"rlmesh/v2 signed";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SignedKind {
    AuthorityState = 20,
    DeviceView = 22,
    HostHealth = 23,
}

impl SignedKind {
    pub fn from_u8(byte: u8) -> Option<Self> {
        match byte {
            20 => Some(Self::AuthorityState),
            22 => Some(Self::DeviceView),
            23 => Some(Self::HostHealth),
            _ => None,
        }
    }

    pub fn as_u8(self) -> u8 {
        self as u8
    }

    fn index(self) -> usize {
        match self {
            Self::AuthorityState => 0,
            Self::DeviceView => 1,
            Self::HostHealth => 2,
        }
    }
}

const KINDS: usize = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SignedHeader {
    pub kind: SignedKind,
    pub host_instance: u64,
    pub seq: u64,
}

impl SignedHeader {
    pub fn to_bytes(&self) -> [u8; HEADER_LEN] {
        let mut out = [0u8; HEADER_LEN];
        out[0] = VERSION;
        out[1] = self.kind.as_u8();
        out[2..10].copy_from_slice(&self.host_instance.to_le_bytes());
        out[10..18].copy_from_slice(&self.seq.to_le_bytes());
        out
    }
}

pub fn signing_input(
    header: &[u8; HEADER_LEN],
    keyexpr: &str,
    body: &[u8],
) -> Result<Vec<u8>, LpTooLong> {
    let mut out = Vec::with_capacity(2 + LABEL.len() + HEADER_LEN + 2 + keyexpr.len() + body.len());
    push_lp(&mut out, LABEL)?;
    out.extend_from_slice(header);
    push_lp(&mut out, keyexpr.as_bytes())?;
    out.extend_from_slice(body);
    Ok(out)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SignError {
    #[error("the key expression is over 65535 bytes")]
    KeyExprTooLong,
    #[error("the host's publication counter is exhausted")]
    SeqExhausted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SignedError {
    #[error("truncated")]
    Truncated,
    #[error("unknown version {0}")]
    Version(u8),
    #[error("unknown kind {0}")]
    UnknownKind(u8),
    #[error("from host instance {0}, not the authenticated one")]
    WrongInstance(u64),
    #[error("seq {0} is not above the last accepted")]
    Stale(u64),
    #[error("the key expression is over 65535 bytes")]
    KeyExprTooLong,
    #[error("bad signature")]
    BadSignature,
    #[error("invalid host signing key")]
    BadKey,
}

/// **Unverified**: never a basis for acting.
pub fn peek(msg: &[u8]) -> Result<Verified<'_>, SignedError> {
    if msg.len() < HEADER_LEN + SIGNATURE_LEN {
        return Err(SignedError::Truncated);
    }
    if msg[0] != VERSION {
        return Err(SignedError::Version(msg[0]));
    }
    let kind = SignedKind::from_u8(msg[1]).ok_or(SignedError::UnknownKind(msg[1]))?;
    let mut word = [0u8; 8];
    word.copy_from_slice(&msg[2..10]);
    let host_instance = u64::from_le_bytes(word);
    word.copy_from_slice(&msg[10..18]);
    let seq = u64::from_le_bytes(word);
    Ok(Verified {
        header: SignedHeader {
            kind,
            host_instance,
            seq,
        },
        body: &msg[HEADER_LEN..msg.len() - SIGNATURE_LEN],
    })
}

pub struct SignedSender {
    key: SigningKey,
    host_instance: u64,
    next: u64,
}

impl core::fmt::Debug for SignedSender {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SignedSender")
            .field("host_instance", &self.host_instance)
            .finish_non_exhaustive()
    }
}

impl SignedSender {
    pub fn new(secret: &[u8; 32], host_instance: u64) -> Self {
        Self {
            key: SigningKey::from_bytes(secret),
            host_instance,
            next: 1,
        }
    }

    pub fn verifying_key(&self) -> [u8; 32] {
        self.key.verifying_key().to_bytes()
    }

    /// After an error the counter is unchanged.
    pub fn sign(
        &mut self,
        kind: SignedKind,
        keyexpr: &str,
        body: &[u8],
    ) -> Result<Vec<u8>, SignError> {
        if self.next == 0 {
            return Err(SignError::SeqExhausted);
        }
        let header = SignedHeader {
            kind,
            host_instance: self.host_instance,
            seq: self.next,
        }
        .to_bytes();
        let input = signing_input(&header, keyexpr, body).map_err(|_| SignError::KeyExprTooLong)?;
        let signature = self.key.sign(&input);
        self.next = self.next.wrapping_add(1);
        let mut out = Vec::with_capacity(HEADER_LEN + body.len() + SIGNATURE_LEN);
        out.extend_from_slice(&header);
        out.extend_from_slice(body);
        out.extend_from_slice(&signature.to_bytes());
        Ok(out)
    }

    #[cfg(test)]
    pub(crate) fn set_next(&mut self, seq: u64) {
        self.next = seq;
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct Verified<'m> {
    pub header: SignedHeader,
    pub body: &'m [u8],
}

#[derive(Debug, Clone)]
pub struct SignedReceiver {
    key: VerifyingKey,
    host_instance: u64,
    last: [Option<u64>; KINDS],
}

impl SignedReceiver {
    /// Refuses a weak (small-order) key.
    pub fn new(host_sign_key: &[u8; 32], host_instance: u64) -> Result<Self, SignedError> {
        let key = VerifyingKey::from_bytes(host_sign_key).map_err(|_| SignedError::BadKey)?;
        if key.is_weak() {
            return Err(SignedError::BadKey);
        }
        Ok(Self {
            key,
            host_instance,
            last: [None; KINDS],
        })
    }

    pub fn last(&self, kind: SignedKind) -> Option<u64> {
        self.last[kind.index()]
    }

    pub fn verify<'m>(
        &mut self,
        keyexpr: &str,
        msg: &'m [u8],
    ) -> Result<Verified<'m>, SignedError> {
        let verified = verify_signature(&self.key, self.host_instance, &self.last, keyexpr, msg)?;
        self.last[verified.header.kind.index()] = Some(verified.header.seq);
        Ok(verified)
    }
}

fn verify_signature<'m>(
    key: &VerifyingKey,
    expected_instance: u64,
    last: &[Option<u64>; KINDS],
    keyexpr: &str,
    msg: &'m [u8],
) -> Result<Verified<'m>, SignedError> {
    let Verified {
        header:
            SignedHeader {
                kind,
                host_instance,
                seq,
            },
        ..
    } = peek(msg)?;
    if host_instance != expected_instance {
        return Err(SignedError::WrongInstance(host_instance));
    }
    if last[kind.index()].is_some_and(|last| seq <= last) {
        return Err(SignedError::Stale(seq));
    }
    let (signed, signature) = msg.split_at(msg.len() - SIGNATURE_LEN);
    let mut header = [0u8; HEADER_LEN];
    header.copy_from_slice(&signed[..HEADER_LEN]);
    let body = &signed[HEADER_LEN..];
    let input = signing_input(&header, keyexpr, body).map_err(|_| SignedError::KeyExprTooLong)?;
    let mut sig = [0u8; SIGNATURE_LEN];
    sig.copy_from_slice(signature);
    // `verify_strict` rejects small-order keys and non-canonical signatures.
    key.verify_strict(&input, &Signature::from_bytes(&sig))
        .map_err(|_| SignedError::BadSignature)?;
    Ok(Verified {
        header: SignedHeader {
            kind,
            host_instance,
            seq,
        },
        body,
    })
}

#[cfg(test)]
mod tests;
