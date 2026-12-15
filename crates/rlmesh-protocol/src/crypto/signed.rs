//! The host's `Signed` broadcasts: authority state, virtual ticks and device views, in
//! clear, signed with the host's Ed25519 key.
//!
//! | Offset | Size | Field |
//! |---|---|---|
//! | 0 | 1 | `version` = 1 |
//! | 1 | 1 | `kind`: 20 authority state, 21 virtual tick, 22 device view |
//! | 2 | 8 | `host_instance` (u64 LE) |
//! | 10 | 8 | `seq` (u64 LE): one counter per host instance, across every kind |
//! | 18 | n | `body` |
//! | 18 + n | 64 | Ed25519 signature over `lp("rlmesh/v2 signed") ‖ header ‖ lp(key expression) ‖ body` |

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};

use super::lp::{LpTooLong, push_lp};
use crate::prelude::*;

/// The envelope version this build writes and reads.
pub const VERSION: u8 = 1;
/// Header length.
pub const HEADER_LEN: usize = 18;
/// Signature length.
pub const SIGNATURE_LEN: usize = 64;
/// The label the signature's input starts with.
pub const LABEL: &[u8] = b"rlmesh/v2 signed";

/// What a `Signed` carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SignedKind {
    /// `AuthorityState` on `host/state`.
    AuthorityState = 20,
    /// `VirtualTick` on `host/tick`.
    VirtualTick = 21,
    /// `DeviceView` on `host/view/{robot}`.
    DeviceView = 22,
    /// `HostHealth` on `host/health`.
    HostHealth = 23,
}

impl SignedKind {
    /// The kind with this byte, if any.
    pub fn from_u8(byte: u8) -> Option<Self> {
        match byte {
            20 => Some(Self::AuthorityState),
            21 => Some(Self::VirtualTick),
            22 => Some(Self::DeviceView),
            23 => Some(Self::HostHealth),
            _ => None,
        }
    }

    /// The wire byte.
    pub fn as_u8(self) -> u8 {
        self as u8
    }

    fn index(self) -> usize {
        usize::from(self.as_u8() - 20)
    }
}

const KINDS: usize = 4;

/// A parsed `Signed` header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SignedHeader {
    /// The kind.
    pub kind: SignedKind,
    /// The host instance that signed it.
    pub host_instance: u64,
    /// The host's publication counter.
    pub seq: u64,
}

impl SignedHeader {
    /// The header's bytes.
    pub fn to_bytes(&self) -> [u8; HEADER_LEN] {
        let mut out = [0u8; HEADER_LEN];
        out[0] = VERSION;
        out[1] = self.kind.as_u8();
        out[2..10].copy_from_slice(&self.host_instance.to_le_bytes());
        out[10..18].copy_from_slice(&self.seq.to_le_bytes());
        out
    }
}

/// The bytes the signature covers.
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

/// Why a broadcast couldn't be signed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SignError {
    /// The key expression is over 65,535 bytes.
    #[error("the key expression is over 65535 bytes")]
    KeyExprTooLong,
    /// Every `seq` of this host instance is used.
    #[error("the host's publication counter is exhausted")]
    SeqExhausted,
}

/// Why a broadcast was dropped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SignedError {
    /// Shorter than a header and a signature.
    #[error("truncated")]
    Truncated,
    /// A version other than 1.
    #[error("unknown version {0}")]
    Version(u8),
    /// The kind byte is not 20, 21 or 22.
    #[error("unknown kind {0}")]
    UnknownKind(u8),
    /// Signed by another host instance than the handshake authenticated.
    #[error("from host instance {0}, not the authenticated one")]
    WrongInstance(u64),
    /// Not above the last `seq` accepted for this kind.
    #[error("seq {0} is not above the last accepted")]
    Stale(u64),
    /// The key expression is over 65,535 bytes.
    #[error("the key expression is over 65535 bytes")]
    KeyExprTooLong,
    /// The signature doesn't verify.
    #[error("bad signature")]
    BadSignature,
    /// The host signing key is not a valid Ed25519 public key, or is a weak (small-order) one.
    #[error("invalid host signing key")]
    BadKey,
}

/// A broadcast's header and body, **unverified**: for a participant's bootstrap read of
/// `host_instance` before its handshake, and for readers that hold no host key.
/// Never a basis for acting.
///
/// # Errors
/// [`SignedError`] for a malformed envelope.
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

/// The host's side: its signing key and its one publication counter.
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
    /// A sender for `host_instance`, signing with the Ed25519 secret `secret`.
    pub fn new(secret: &[u8; 32], host_instance: u64) -> Self {
        Self {
            key: SigningKey::from_bytes(secret),
            host_instance,
            next: 1,
        }
    }

    /// The public key receivers verify with (`HandshakeAccept.host_sign_key`).
    pub fn verifying_key(&self) -> [u8; 32] {
        self.key.verifying_key().to_bytes()
    }

    /// Sign `body` as the next publication, of `kind`, on `keyexpr`.
    ///
    /// # Errors
    /// [`SignError`]; the counter is unchanged then.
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

/// A verified broadcast.
#[derive(Debug, PartialEq, Eq)]
pub struct Verified<'m> {
    /// The header.
    pub header: SignedHeader,
    /// The body, in clear.
    pub body: &'m [u8],
}

/// A receiver's side: the host's key and instance from the handshake (`HandshakeAccept`),
/// and the last `seq` accepted per kind.
#[derive(Debug, Clone)]
pub struct SignedReceiver {
    key: VerifyingKey,
    host_instance: u64,
    last: [Option<u64>; KINDS],
}

impl SignedReceiver {
    /// A receiver of `host_instance`'s broadcasts, signed by `host_sign_key`.
    ///
    /// # Errors
    /// [`SignedError::BadKey`] if the key is not a valid Ed25519 point or
    /// is weak (small-order).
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

    /// The last `seq` accepted for `kind`.
    pub fn last(&self, kind: SignedKind) -> Option<u64> {
        self.last[kind.index()]
    }

    /// Verify `msg`, received on `keyexpr`, and record its `seq`.
    ///
    /// # Errors
    /// [`SignedError`]; nothing is recorded then.
    pub fn verify<'m>(
        &mut self,
        keyexpr: &str,
        msg: &'m [u8],
    ) -> Result<Verified<'m>, SignedError> {
        let verified = verify_signature(&self.key, self.host_instance, &self.last, keyexpr, msg)?;
        self.last[verified.header.kind.index()] = Some(verified.header.seq);
        Ok(verified)
    }

    /// A verifier of this receiver's broadcasts for another task, which keeps its own floor:
    /// the signature check is a function of the bytes and the key, and on a board it takes
    /// longer than a control period.
    pub fn checker(&self) -> SignedChecker {
        SignedChecker {
            key: self.key,
            host_instance: self.host_instance,
            last: self.last,
        }
    }

    /// Takes a broadcast [`SignedChecker::check`] verified, as [`Self::verify`] would: it must
    /// come from this receiver's key and host instance and have been received on `keyexpr`, and
    /// it is held to this receiver's floor.
    ///
    /// # Errors
    /// [`SignedError`]; nothing is recorded then.
    pub fn take<'m>(
        &mut self,
        keyexpr: &str,
        checked: &'m Checked,
    ) -> Result<Verified<'m>, SignedError> {
        if checked.key != self.key.to_bytes() {
            return Err(SignedError::BadSignature);
        }
        if checked.keyexpr != keyexpr {
            return Err(SignedError::BadSignature);
        }
        let verified = peek(&checked.msg)?;
        let SignedHeader {
            kind,
            host_instance,
            seq,
        } = verified.header;
        if host_instance != self.host_instance {
            return Err(SignedError::WrongInstance(host_instance));
        }
        if self.last[kind.index()].is_some_and(|last| seq <= last) {
            return Err(SignedError::Stale(seq));
        }
        self.last[kind.index()] = Some(seq);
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

/// [`SignedReceiver`]'s signature check, apart from the receiver: a task that holds this
/// verifies broadcasts while the receiver's own task does something else, and hands over
/// each as a [`Checked`].
#[derive(Debug, Clone)]
pub struct SignedChecker {
    key: VerifyingKey,
    host_instance: u64,
    last: [Option<u64>; KINDS],
}

impl SignedChecker {
    /// Verifies `msg`, received on `keyexpr`, as [`SignedReceiver::verify`] does.
    ///
    /// # Errors
    /// [`SignedError`]; nothing is recorded then.
    pub fn check(&mut self, keyexpr: &str, msg: Vec<u8>) -> Result<Checked, SignedError> {
        let header =
            verify_signature(&self.key, self.host_instance, &self.last, keyexpr, &msg)?.header;
        self.last[header.kind.index()] = Some(header.seq);
        Ok(Checked {
            key: self.key.to_bytes(),
            keyexpr: String::from(keyexpr),
            msg,
        })
    }
}

/// A broadcast whose signature a [`SignedChecker`] verified, and the only way to give
/// [`SignedReceiver::take`] one: its fields are private, so nothing unverified can be
/// presented as verified.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Checked {
    key: [u8; 32],
    keyexpr: String,
    msg: Vec<u8>,
}

#[cfg(test)]
mod tests;
