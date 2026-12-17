//! The `Sealed` envelope: a 15-byte header, the body (encrypted or not) and a Poly1305 tag,
//! under ChaCha20-Poly1305.
//!
//! | Offset | Size | Field |
//! |---|---|---|
//! | 0 | 1 | `version` = 1 |
//! | 1 | 1 | `flags`: bit 0 = encrypted, every other bit 0 |
//! | 2 | 1 | `kind` ([`Kind`]) |
//! | 3 | 4 | `key_id` (u32 LE) |
//! | 7 | 8 | `seq` (u64 LE) |
//! | 15 | n | `body` |
//! | 15 + n | 16 | tag |
//!
//! Nonce = `kind` ‖ 3 zero bytes ‖ `seq` (u64 LE). Encrypted: AAD = `header ‖ lp(key
//! expression)`, plaintext = body. Integrity only: AAD = `header ‖ lp(key expression) ‖ body`,
//! plaintext empty.
//!
//! Whether a message is encrypted is never chosen per message: it is the kind's level, or for
//! kinds 7–9, 11, 12 and 14 the key's [`Security`]. A message whose flag doesn't match is
//! rejected. Keys go into one [`SealSender`] or [`SealReceiver`] by value, and a sender's
//! counters start at 1 and never restart, so a (key, kind, seq) nonce is never reused.

use bytes::{Buf, BufMut, Bytes};
use chacha20poly1305::aead::{AeadInPlace, KeyInit};
use chacha20poly1305::{ChaCha20Poly1305, Nonce, Tag};
use zeroize::Zeroizing;

use super::Key;
use super::lp::{LpTooLong, lp_prefix};
use super::mac::Mac;
use super::replay::{ReplayWindow, Replayed};
use crate::prelude::*;
use crate::segments::{SegmentBuf, Segments};

/// The envelope version this build writes and reads.
pub const VERSION: u8 = 1;
/// Header length.
pub const HEADER_LEN: usize = 15;
/// Tag length.
pub const TAG_LEN: usize = 16;
/// Bytes a `Sealed` adds to its body.
pub const OVERHEAD: usize = HEADER_LEN + TAG_LEN;
/// `flags` bit 0: the body is encrypted.
pub const FLAG_ENCRYPTED: u8 = 1;

/// What a `Sealed` carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Kind {
    /// A ctl request.
    CtlRequest = 1,
    /// A ctl reply.
    CtlReply = 2,
    /// A heartbeat.
    Heartbeat = 3,
    /// A heartbeat echo.
    HeartbeatEcho = 4,
    /// A participant report.
    ParticipantReport = 5,
    /// A key delivery.
    KeyDelivery = 6,
    /// An action chunk.
    ActionChunk = 7,
    /// A sample.
    Sample = 8,
    /// An `_applied` entry.
    Applied = 9,
    /// A history page.
    HistoryPage = 10,
    /// A lockstep request.
    LockstepRequest = 11,
    /// A lockstep reply.
    LockstepReply = 12,
    /// An e-stop signal.
    EstopSignal = 13,
    /// A history query.
    HistoryQuery = 15,
    /// Pairing: `PairCommit`.
    PairCommit = 16,
    /// Pairing: `PairNonce`.
    PairNonce = 17,
    /// Pairing: `PairReveal`.
    PairReveal = 18,
    /// Pairing: `PairWait` and its `PairResult` reply.
    PairWait = 19,
    /// A robot's device view, sealed under its own `k_down`: what a board opens instead of
    /// checking the host's signature on every view.
    DeviceView = 20,
    /// A robot's probe on the host's datagram path, under its `k_up`: the host sends a robot's
    /// datagrams only to an address it opened one from.
    DatagramProbe = 21,
}

/// A kind's level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Protection {
    /// Always encrypted.
    Encrypted,
    /// Always integrity only.
    IntegrityOnly,
    /// The key's [`Security`]: the part's, stream's or lease's level.
    Configured,
}

/// The level of a key's configured kinds (`Key.security`): `sign` (integrity only) or
/// `seal` (encrypted).
///
/// The host issues `Seal` when any part the key's scope covers is `seal`, and `Sign` otherwise,
/// so a `k_cmd` or `k_obs` for a lease mixing both is `Seal` for all of its parts. `k_estop` is
/// always `Sign`; `k_up`/`k_down` are always `Seal`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Security {
    /// Integrity only: a MAC under the key, so every holder of the key (a stream's readers too)
    /// can make one.
    Mac,
    /// Encrypted.
    Seal,
}

impl Kind {
    /// The kind with this byte, if any.
    pub fn from_u8(byte: u8) -> Option<Self> {
        use Kind::*;
        Some(match byte {
            1 => CtlRequest,
            2 => CtlReply,
            3 => Heartbeat,
            4 => HeartbeatEcho,
            5 => ParticipantReport,
            6 => KeyDelivery,
            7 => ActionChunk,
            8 => Sample,
            9 => Applied,
            10 => HistoryPage,
            11 => LockstepRequest,
            12 => LockstepReply,
            13 => EstopSignal,
            15 => HistoryQuery,
            16 => PairCommit,
            17 => PairNonce,
            18 => PairReveal,
            19 => PairWait,
            20 => DeviceView,
            21 => DatagramProbe,
            _ => return None,
        })
    }

    /// The wire byte.
    pub fn as_u8(self) -> u8 {
        self as u8
    }

    /// The kind's level: kinds under `k_up`/`k_down` (1–6, 10, 15, 20, 21) and pairing (16–19)
    /// are always encrypted, e-stop signals (13) never, and 7, 8, 9, 11 and 12 follow their
    /// key's [`Security`].
    pub fn protection(self) -> Protection {
        use Kind::*;
        match self {
            CtlRequest | CtlReply | Heartbeat | HeartbeatEcho | ParticipantReport | KeyDelivery
            | HistoryPage | HistoryQuery | PairCommit | PairNonce | PairReveal | PairWait
            | DeviceView | DatagramProbe => Protection::Encrypted,
            EstopSignal => Protection::IntegrityOnly,
            ActionChunk | Sample | Applied | LockstepRequest | LockstepReply => {
                Protection::Configured
            }
        }
    }

    /// Whether this kind is encrypted under a key of `security`.
    pub fn encrypted(self, security: Security) -> bool {
        match self.protection() {
            Protection::Encrypted => true,
            Protection::IntegrityOnly => false,
            Protection::Configured => security == Security::Seal,
        }
    }

    fn index(self) -> usize {
        usize::from(self.as_u8()) - 1
    }
}

const KINDS: usize = 21;

/// The kinds a key may carry (its purpose and scope).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KindSet(u32);

impl KindSet {
    /// Every kind.
    pub const ALL: Self = Self(((1 << KINDS) - 1) << 1);
    #[cfg(test)]
    pub(crate) const PAIRING: Self = Self::of_const(&[16, 17, 18, 19]);

    /// Exactly these kinds.
    pub fn of(kinds: &[Kind]) -> Self {
        Self(kinds.iter().fold(0, |set, k| set | 1 << k.as_u8()))
    }

    /// Exactly the kinds with these bytes (bytes that name no kind are ignored).
    pub const fn of_const(kinds: &[u8]) -> Self {
        let mut set = 0u32;
        let mut i = 0;
        while i < kinds.len() {
            if kinds[i] >= 1 && kinds[i] as usize <= KINDS {
                set |= 1 << kinds[i];
            }
            i += 1;
        }
        Self(set)
    }

    /// Whether `kind` is in the set.
    pub fn contains(self, kind: Kind) -> bool {
        self.0 & 1 << kind.as_u8() != 0
    }
}

/// A parsed `Sealed` header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    /// Whether the body is encrypted (flags bit 0).
    pub encrypted: bool,
    /// The kind.
    pub kind: Kind,
    /// The key the message is sealed under.
    pub key_id: u32,
    /// The sender's counter for (key, kind).
    pub seq: u64,
}

impl Header {
    /// The header's bytes.
    pub fn to_bytes(&self) -> [u8; HEADER_LEN] {
        let mut out = [0u8; HEADER_LEN];
        out[0] = VERSION;
        out[1] = if self.encrypted { FLAG_ENCRYPTED } else { 0 };
        out[2] = self.kind.as_u8();
        out[3..7].copy_from_slice(&self.key_id.to_le_bytes());
        out[7..15].copy_from_slice(&self.seq.to_le_bytes());
        out
    }

    /// Parse the header at the front of `msg`, so a receiver can find the key named by
    /// `key_id`.
    ///
    /// # Errors
    /// [`OpenError`] for a short message, a version other than 1, an unknown
    /// flag bit or kind, or a flag a fixed-level kind forbids.
    pub fn parse(msg: &[u8]) -> Result<Self, OpenError> {
        if msg.len() < OVERHEAD {
            return Err(OpenError::Truncated);
        }
        let mut head = [0u8; HEADER_LEN];
        head.copy_from_slice(&msg[..HEADER_LEN]);
        Self::decode(&head)
    }

    /// [`parse`](Self::parse) for a message held in several buffers.
    ///
    /// # Errors
    /// [`OpenError`], as [`parse`](Self::parse).
    pub fn parse_segments(msg: &SegmentBuf<'_>) -> Result<Self, OpenError> {
        if msg.remaining() < OVERHEAD {
            return Err(OpenError::Truncated);
        }
        Self::decode(&msg.peek().ok_or(OpenError::Truncated)?)
    }

    fn decode(msg: &[u8; HEADER_LEN]) -> Result<Self, OpenError> {
        if msg[0] != VERSION {
            return Err(OpenError::Version(msg[0]));
        }
        if msg[1] & !FLAG_ENCRYPTED != 0 {
            return Err(OpenError::Flags(msg[1]));
        }
        let kind = Kind::from_u8(msg[2]).ok_or(OpenError::UnknownKind(msg[2]))?;
        let encrypted = msg[1] & FLAG_ENCRYPTED != 0;
        let fixed = match kind.protection() {
            Protection::Encrypted => Some(true),
            Protection::IntegrityOnly => Some(false),
            Protection::Configured => None,
        };
        if fixed.is_some_and(|want| want != encrypted) {
            return Err(OpenError::Protection(kind));
        }
        let key_id = u32::from_le_bytes([msg[3], msg[4], msg[5], msg[6]]);
        let mut seq = [0u8; 8];
        seq.copy_from_slice(&msg[7..15]);
        Ok(Self {
            encrypted,
            kind,
            key_id,
            seq: u64::from_le_bytes(seq),
        })
    }
}

/// Where the body of an integrity-only message lies, **unverified**: for an observer that
/// records or displays what was sent (a recorder, a cockpit) without the key to verify it,
/// and never acts on it.
pub fn unverified_body(msg: &[u8]) -> Option<core::ops::Range<usize>> {
    let header = Header::parse(msg).ok()?;
    (!header.encrypted).then(|| HEADER_LEN..msg.len() - TAG_LEN)
}

/// The nonce of (kind, seq): `kind` ‖ 3 zero bytes ‖ `seq` (u64 LE).
pub fn nonce(kind: Kind, seq: u64) -> [u8; 12] {
    let mut out = [0u8; 12];
    out[0] = kind.as_u8();
    out[4..].copy_from_slice(&seq.to_le_bytes());
    out
}

/// An encrypted message's AAD up to this size is built on the stack; a larger one costs one
/// heap allocation per seal or open. An integrity-only message's is never built: its tag is
/// computed over the header, the key expression and the body where they lie.
pub const INLINE_AAD: usize = 256;

fn with_aad<R>(
    header: &[u8; HEADER_LEN],
    keyexpr: &str,
    f: impl FnOnce(&[u8]) -> R,
) -> Result<R, LpTooLong> {
    let prefix = lp_prefix(keyexpr.as_bytes())?;
    let len = HEADER_LEN + 2 + keyexpr.len();
    let parts: [&[u8]; 3] = [header, &prefix, keyexpr.as_bytes()];
    if len <= INLINE_AAD {
        let mut buf = [0u8; INLINE_AAD];
        let mut at = 0;
        for part in parts {
            buf[at..at + part.len()].copy_from_slice(part);
            at += part.len();
        }
        Ok(f(&buf[..len]))
    } else {
        Ok(f(&parts.concat()))
    }
}

fn integrity_tag(
    key: &[u8; 32],
    header: &Header,
    keyexpr: &str,
    body: impl FnOnce(&mut Mac),
) -> Result<[u8; TAG_LEN], LpTooLong> {
    let prefix = lp_prefix(keyexpr.as_bytes())?;
    let mut mac = Mac::new(key, &nonce(header.kind, header.seq));
    mac.update(&header.to_bytes());
    mac.update(&prefix);
    mac.update(keyexpr.as_bytes());
    body(&mut mac);
    Ok(mac.finish())
}

fn held(key: &Key) -> Zeroizing<[u8; 32]> {
    let mut held = Zeroizing::new([0u8; 32]);
    held.copy_from_slice(key.as_bytes());
    held
}

fn same_tag(a: &[u8; TAG_LEN], b: &[u8; TAG_LEN]) -> bool {
    subtle::ConstantTimeEq::ct_eq(&a[..], &b[..]).into()
}

/// Why a message couldn't be sealed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SealError {
    /// The key expression is over 65,535 bytes.
    #[error("the key expression is over 65535 bytes")]
    KeyExprTooLong,
    /// The kind is not one this key carries.
    #[error("kind {0:?} is not carried by this key")]
    WrongKind(Kind),
    /// Every `seq` of this (key, kind) is used: the key must be replaced.
    #[error("the seq counter of kind {0:?} is exhausted")]
    SeqExhausted(Kind),
    /// The body is too long for the AEAD.
    #[error("the body is too long to seal")]
    TooLong,
}

/// Why a message was dropped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum OpenError {
    /// Shorter than a header and a tag.
    #[error("truncated")]
    Truncated,
    /// A version other than 1.
    #[error("unknown version {0}")]
    Version(u8),
    /// A flag bit other than bit 0 is set.
    #[error("unknown flags {0:#04x}")]
    Flags(u8),
    /// The kind byte names no kind.
    #[error("unknown kind {0}")]
    UnknownKind(u8),
    /// The encrypted flag doesn't match the kind's level (or, for a configured kind, the key's
    /// security).
    #[error("kind {0:?} at the wrong protection")]
    Protection(Kind),
    /// The kind is not one this key carries.
    #[error("kind {0:?} is not carried by this key")]
    WrongKind(Kind),
    /// Sealed under another key.
    #[error("sealed under key {0}, not this one")]
    WrongKey(u32),
    /// The key expression is over 65,535 bytes.
    #[error("the key expression is over 65535 bytes")]
    KeyExprTooLong,
    /// Seen before, or older than the window.
    #[error(transparent)]
    Replayed(#[from] Replayed),
    /// The tag doesn't verify: the wrong key or key expression, or a changed header, body or
    /// tag.
    #[error("authentication failed")]
    Auth,
}

/// The sending side of one key: a dense `seq` counter per kind, from 1.
///
/// Callers sharing one across tasks hold one lock per (key, kind) across sealing and enqueuing.
pub struct SealSender {
    aead: ChaCha20Poly1305,
    key: Zeroizing<[u8; 32]>,
    key_id: u32,
    kinds: KindSet,
    security: Security,
    next: [u64; KINDS],
}

impl core::fmt::Debug for SealSender {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SealSender")
            .field("key_id", &self.key_id)
            .finish_non_exhaustive()
    }
}

impl SealSender {
    /// The sender under `key` (id `key_id`) for `kinds`, at `security` for the configured
    /// kinds.
    pub fn new(key_id: u32, key: Key, kinds: KindSet, security: Security) -> Self {
        Self {
            aead: ChaCha20Poly1305::new(key.as_bytes().into()),
            key: held(&key),
            key_id,
            kinds,
            security,
            next: [1; KINDS],
        }
    }

    /// The key's id.
    pub fn key_id(&self) -> u32 {
        self.key_id
    }

    /// Seal `body` as the next message of `kind` on `keyexpr`, encrypted as the kind and the
    /// key's security say.
    ///
    /// # Errors
    /// [`SealError`]; the counter is unchanged then.
    pub fn seal(&mut self, kind: Kind, keyexpr: &str, body: &[u8]) -> Result<Vec<u8>, SealError> {
        let mut out = Vec::with_capacity(OVERHEAD + body.len());
        self.seal_to(kind, keyexpr, body, &mut out)?;
        Ok(out)
    }

    /// [`seal`](Self::seal), appending to `out` (which a caller can reuse).
    ///
    /// # Errors
    /// [`SealError`]; the counter is unchanged then.
    pub fn seal_to(
        &mut self,
        kind: Kind,
        keyexpr: &str,
        body: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<(), SealError> {
        let sealing = self.peek(kind)?;
        let next = sealing.seq.wrapping_add(1);
        sealing.finish_to(keyexpr, body, out)?;
        self.next[kind.index()] = next;
        Ok(())
    }

    /// Takes the next `seq` of `kind` and hands the sealing to the caller, to finish without
    /// the lock it holds this sender under (a large body then never holds up the key's other
    /// users).
    ///
    /// # Errors
    /// [`SealError`] for a kind this key doesn't carry or an exhausted
    /// counter.
    pub fn begin(&mut self, kind: Kind) -> Result<Sealing, SealError> {
        let sealing = self.peek(kind)?;
        self.next[kind.index()] = sealing.seq.wrapping_add(1);
        Ok(sealing)
    }

    fn peek(&self, kind: Kind) -> Result<Sealing, SealError> {
        if !self.kinds.contains(kind) {
            return Err(SealError::WrongKind(kind));
        }
        let seq = self.next[kind.index()];
        if seq == 0 {
            return Err(SealError::SeqExhausted(kind));
        }
        let header = Header {
            encrypted: kind.encrypted(self.security),
            kind,
            key_id: self.key_id,
            seq,
        };
        Ok(Sealing {
            aead: self.aead.clone(),
            key: self.key.clone(),
            header,
            seq,
        })
    }

    #[cfg(test)]
    pub(crate) fn set_next(&mut self, kind: Kind, seq: u64) {
        self.next[kind.index()] = seq;
    }
}

/// One message being sealed, its `seq` taken ([`SealSender::begin`]).
pub struct Sealing {
    aead: ChaCha20Poly1305,
    key: Zeroizing<[u8; 32]>,
    header: Header,
    seq: u64,
}

impl core::fmt::Debug for Sealing {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Sealing")
            .field("header", &self.header)
            .finish_non_exhaustive()
    }
}

impl Sealing {
    /// Seals `body` on `keyexpr`, appending to `out` (unchanged on error).
    ///
    /// # Errors
    /// [`SealError`].
    pub fn finish_to(self, keyexpr: &str, body: &[u8], out: &mut Vec<u8>) -> Result<(), SealError> {
        let start = out.len();
        out.extend_from_slice(&self.header.to_bytes());
        out.extend_from_slice(body);
        let sealed = if self.header.encrypted {
            self.encrypt(keyexpr, &mut out[start + HEADER_LEN..])
        } else {
            integrity_tag(&self.key, &self.header, keyexpr, |mac| mac.update(body))
                .map_err(|LpTooLong| SealError::KeyExprTooLong)
        };
        match sealed {
            Ok(tag) => {
                out.extend_from_slice(&tag);
                Ok(())
            }
            Err(err) => {
                out.truncate(start);
                Err(err)
            }
        }
    }

    /// Seals the body `encode` writes on `keyexpr` and returns the message in the buffers it
    /// lies in: an integrity-only body is tagged where it is, so a buffer `encode` shares is
    /// never copied; an encrypted one is joined into one buffer first.
    ///
    /// # Errors
    /// [`SealError`].
    pub fn finish_segments(
        self,
        keyexpr: &str,
        encode: impl FnOnce(&mut Segments),
    ) -> Result<Vec<Bytes>, SealError> {
        let mut out = Segments::new();
        out.put_slice(&self.header.to_bytes());
        encode(&mut out);
        if self.header.encrypted {
            let mut joined = out.into_vec(TAG_LEN);
            let tag = self.encrypt(keyexpr, &mut joined[HEADER_LEN..])?;
            joined.extend_from_slice(&tag);
            return Ok(vec![Bytes::from(joined)]);
        }
        let tag = integrity_tag(&self.key, &self.header, keyexpr, |mac| {
            let mut skip = HEADER_LEN;
            out.for_each(|segment| {
                let skipped = skip.min(segment.len());
                skip -= skipped;
                mac.update(&segment[skipped..]);
            });
        })
        .map_err(|LpTooLong| SealError::KeyExprTooLong)?;
        out.put_slice(&tag);
        Ok(out.finish())
    }

    fn encrypt(&self, keyexpr: &str, body: &mut [u8]) -> Result<[u8; TAG_LEN], SealError> {
        let nonce = Nonce::from(nonce(self.header.kind, self.seq));
        match with_aad(&self.header.to_bytes(), keyexpr, |aad| {
            self.aead.encrypt_in_place_detached(&nonce, aad, body)
        }) {
            Ok(Ok(tag)) => Ok(tag.into()),
            Ok(Err(_)) => Err(SealError::TooLong),
            Err(LpTooLong) => Err(SealError::KeyExprTooLong),
        }
    }
}

/// One message being opened ([`SealReceiver::begin`]): its header passed the key's checks
/// and its replay window.
pub struct Opening {
    aead: ChaCha20Poly1305,
    key: Zeroizing<[u8; 32]>,
    header: Header,
}

impl core::fmt::Debug for Opening {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Opening")
            .field("header", &self.header)
            .finish_non_exhaustive()
    }
}

impl Opening {
    /// The header.
    pub fn header(&self) -> &Header {
        &self.header
    }

    /// Verifies (and decrypts) `msg`, received on `keyexpr`, in place, without the lock its
    /// receiver is held under; then [`SealReceiver::commit`] its `seq`.
    ///
    /// # Errors
    /// [`OpenError`]. `msg` may hold garbage after a failed decryption.
    pub fn finish<'m>(&self, keyexpr: &str, msg: &'m mut [u8]) -> Result<Opened<'m>, OpenError> {
        if Header::parse(msg)? != self.header {
            return Err(OpenError::Auth);
        }
        let header = self.header;
        let (_, rest) = msg.split_at_mut(HEADER_LEN);
        let (body, tag) = rest.split_at_mut(rest.len() - TAG_LEN);
        let mut sent = [0u8; TAG_LEN];
        sent.copy_from_slice(tag);
        if header.encrypted {
            self.decrypt(keyexpr, body, &sent)?;
        } else {
            self.verify(keyexpr, &sent, |mac| mac.update(body))?;
        }
        Ok(Opened { header, body })
    }

    /// [`finish`](Self::finish) for a message held in several buffers. An integrity-only
    /// body is verified where it lies and returned as those buffers; an encrypted one is
    /// joined into one buffer and decrypted there.
    ///
    /// The integrity-only body is read once to verify it and again by whoever decodes it, so
    /// `msg` must be memory no other process can write: bytes from memory another process
    /// shares are copied first and the copy is what is verified.
    ///
    /// # Errors
    /// [`OpenError`].
    pub fn finish_segments<'m>(
        &self,
        keyexpr: &str,
        msg: &SegmentBuf<'m>,
    ) -> Result<Body<'m>, OpenError> {
        if Header::parse_segments(msg)? != self.header {
            return Err(OpenError::Auth);
        }
        let end = msg.remaining() - TAG_LEN;
        let (Some(body), Some(sent)) = (
            msg.slice(HEADER_LEN, end),
            msg.slice(end, end + TAG_LEN).and_then(|tag| tag.peek()),
        ) else {
            return Err(OpenError::Truncated);
        };
        if self.header.encrypted {
            let mut joined = Vec::with_capacity(body.remaining());
            body.for_each_chunk(|chunk| joined.extend_from_slice(chunk));
            self.decrypt(keyexpr, &mut joined, &sent)?;
            return Ok(Body::Decrypted(Bytes::from(joined)));
        }
        self.verify(keyexpr, &sent, |mac| {
            body.for_each_chunk(|chunk| mac.update(chunk));
        })?;
        Ok(Body::Clear(body))
    }

    fn decrypt(
        &self,
        keyexpr: &str,
        body: &mut [u8],
        tag: &[u8; TAG_LEN],
    ) -> Result<(), OpenError> {
        let nonce = Nonce::from(nonce(self.header.kind, self.header.seq));
        match with_aad(&self.header.to_bytes(), keyexpr, |aad| {
            self.aead
                .decrypt_in_place_detached(&nonce, aad, body, Tag::from_slice(tag))
        }) {
            Ok(Ok(())) => Ok(()),
            Ok(Err(_)) => Err(OpenError::Auth),
            Err(LpTooLong) => Err(OpenError::KeyExprTooLong),
        }
    }

    fn verify(
        &self,
        keyexpr: &str,
        sent: &[u8; TAG_LEN],
        body: impl FnOnce(&mut Mac),
    ) -> Result<(), OpenError> {
        let tag = integrity_tag(&self.key, &self.header, keyexpr, body)
            .map_err(|LpTooLong| OpenError::KeyExprTooLong)?;
        if same_tag(&tag, sent) {
            Ok(())
        } else {
            Err(OpenError::Auth)
        }
    }
}

/// The verified body of a message opened from several buffers
/// ([`Opening::finish_segments`]).
#[derive(Debug)]
pub enum Body<'m> {
    /// An integrity-only body: the message's own bytes.
    Clear(SegmentBuf<'m>),
    /// A decrypted body.
    Decrypted(Bytes),
}

/// An opened message: its header and its body (decrypted in place).
#[derive(Debug, PartialEq, Eq)]
pub struct Opened<'m> {
    /// The header.
    pub header: Header,
    /// The body.
    pub body: &'m [u8],
}

impl Opened<'_> {
    /// Whether the body was encrypted.
    pub fn encrypted(&self) -> bool {
        self.header.encrypted
    }
}

/// The receiving side of one key: a replay window per kind.
pub struct SealReceiver {
    aead: ChaCha20Poly1305,
    key: Zeroizing<[u8; 32]>,
    key_id: u32,
    kinds: KindSet,
    security: Security,
    windows: [ReplayWindow; KINDS],
}

impl core::fmt::Debug for SealReceiver {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SealReceiver")
            .field("key_id", &self.key_id)
            .finish_non_exhaustive()
    }
}

impl SealReceiver {
    /// A receiver of `key` (id `key_id`) for `kinds`, expecting `security` for the configured
    /// kinds.
    pub fn new(key_id: u32, key: Key, kinds: KindSet, security: Security) -> Self {
        Self {
            aead: ChaCha20Poly1305::new(key.as_bytes().into()),
            key: held(&key),
            key_id,
            kinds,
            security,
            windows: [ReplayWindow::new(); KINDS],
        }
    }

    /// The key's id.
    pub fn key_id(&self) -> u32 {
        self.key_id
    }

    /// Open `msg`, received on `keyexpr`, in place: check the header and its protection, the
    /// replay window and the tag, decrypt, then record the `seq`.
    ///
    /// # Errors
    /// [`OpenError`]; the window is unchanged then. `msg` may hold
    /// garbage after a failed decryption.
    pub fn open<'m>(&mut self, keyexpr: &str, msg: &'m mut [u8]) -> Result<Opened<'m>, OpenError> {
        let opening = self.begin(msg)?;
        let opened = opening.finish(keyexpr, msg)?;
        self.commit(&opened.header)?;
        Ok(opened)
    }

    /// Checks `msg`'s header (its key, kind and protection) and replay window, and hands the
    /// verification to the caller, to finish without the lock it holds this receiver under.
    ///
    /// # Errors
    /// [`OpenError`].
    pub fn begin(&self, msg: &[u8]) -> Result<Opening, OpenError> {
        self.begin_parsed(Header::parse(msg)?)
    }

    /// [`begin`](Self::begin) on a header already parsed from the message.
    ///
    /// # Errors
    /// [`OpenError`].
    pub fn begin_parsed(&self, header: Header) -> Result<Opening, OpenError> {
        let opening = self.check(header)?;
        self.windows[header.kind.index()].check(header.seq)?;
        Ok(opening)
    }

    /// [`Self::begin`] for a caller that keeps its own replay window for this flow (one per
    /// subscription): the header checks only.
    ///
    /// # Errors
    /// [`OpenError`].
    pub fn begin_unwindowed(&self, msg: &[u8]) -> Result<Opening, OpenError> {
        self.check(Header::parse(msg)?)
    }

    fn check(&self, header: Header) -> Result<Opening, OpenError> {
        if header.key_id != self.key_id {
            return Err(OpenError::WrongKey(header.key_id));
        }
        if !self.kinds.contains(header.kind) {
            return Err(OpenError::WrongKind(header.kind));
        }
        if header.encrypted != header.kind.encrypted(self.security) {
            return Err(OpenError::Protection(header.kind));
        }
        Ok(Opening {
            aead: self.aead.clone(),
            key: self.key.clone(),
            header,
        })
    }

    /// Records the `seq` of a message an [`Opening`] verified: a second copy that verified
    /// meanwhile is refused here.
    ///
    /// # Errors
    /// [`OpenError::Replayed`].
    pub fn commit(&mut self, header: &Header) -> Result<(), OpenError> {
        Ok(self.windows[header.kind.index()].insert(header.seq)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEYEXPR: &str = "rlmesh/v2/acme/s/demo/p/arm/ctl";

    fn pair(security: Security) -> (SealSender, SealReceiver) {
        (
            SealSender::new(42, Key::from_bytes([7; 32]), KindSet::ALL, security),
            SealReceiver::new(42, Key::from_bytes([7; 32]), KindSet::ALL, security),
        )
    }

    #[test]
    fn round_trips_at_each_level() {
        let (mut tx, mut rx) = pair(Security::Mac);
        let mut msg = tx.seal(Kind::CtlRequest, KEYEXPR, b"attach").unwrap();
        assert_eq!(msg.len(), OVERHEAD + 6);
        assert_ne!(
            &msg[HEADER_LEN..HEADER_LEN + 6],
            b"attach",
            "always encrypted"
        );
        let opened = rx.open(KEYEXPR, &mut msg).unwrap();
        assert_eq!(opened.body, b"attach");
        assert_eq!(
            opened.header,
            Header {
                encrypted: true,
                kind: Kind::CtlRequest,
                key_id: 42,
                seq: 1
            }
        );

        let mut msg = tx.seal(Kind::EstopSignal, KEYEXPR, b"stop").unwrap();
        assert_eq!(&msg[HEADER_LEN..HEADER_LEN + 4], b"stop", "in clear");
        let opened = rx.open(KEYEXPR, &mut msg).unwrap();
        assert_eq!(opened.body, b"stop");
        assert!(!opened.encrypted());
        assert_eq!(opened.header.seq, 1, "one counter per kind");

        for body in [&[][..], &[5u8; 1000][..]] {
            let mut msg = tx.seal(Kind::Sample, KEYEXPR, body).unwrap();
            assert!(!Header::parse(&msg).unwrap().encrypted);
            assert_eq!(rx.open(KEYEXPR, &mut msg).unwrap().body, body);
        }
        let (mut tx, mut rx) = pair(Security::Seal);
        for body in [&[][..], &[5u8; 1000][..]] {
            let mut msg = tx.seal(Kind::Sample, KEYEXPR, body).unwrap();
            assert!(Header::parse(&msg).unwrap().encrypted);
            assert_eq!(rx.open(KEYEXPR, &mut msg).unwrap().body, body);
        }
        let mut msg = tx.seal(Kind::EstopSignal, KEYEXPR, b"stop").unwrap();
        assert!(
            !rx.open(KEYEXPR, &mut msg).unwrap().encrypted(),
            "13 stays integrity only"
        );
    }

    #[test]
    fn counters_are_dense_per_kind() {
        let (mut tx, _) = pair(Security::Mac);
        let seqs: Vec<u64> = [Kind::Sample, Kind::Sample, Kind::Applied, Kind::Sample]
            .into_iter()
            .map(|k| {
                Header::parse(&tx.seal(k, KEYEXPR, b"").unwrap())
                    .unwrap()
                    .seq
            })
            .collect();
        assert_eq!(seqs, [1, 2, 1, 3]);
    }

    #[test]
    fn rejects_bad_headers() {
        let (mut tx, mut rx) = pair(Security::Seal);
        let good = tx.seal(Kind::Sample, KEYEXPR, b"x").unwrap();

        let mut msg = good.clone();
        msg[0] = 2;
        assert_eq!(rx.open(KEYEXPR, &mut msg), Err(OpenError::Version(2)));
        for flags in [0b10, 0b11, 0x80] {
            let mut msg = good.clone();
            msg[1] = flags;
            assert_eq!(rx.open(KEYEXPR, &mut msg), Err(OpenError::Flags(flags)));
        }
        for kind in [0, 22, 23, 255] {
            let mut msg = good.clone();
            msg[2] = kind;
            assert_eq!(
                rx.open(KEYEXPR, &mut msg),
                Err(OpenError::UnknownKind(kind))
            );
        }
        assert_eq!(
            rx.open(KEYEXPR, &mut good.clone()[..OVERHEAD - 1]),
            Err(OpenError::Truncated)
        );
        assert!(rx.open(KEYEXPR, &mut good.clone()).is_ok());
    }

    #[test]
    fn rejects_a_flag_that_does_not_match_the_kinds_level() {
        let (mut tx, mut rx) = pair(Security::Seal);
        let mut msg = tx.seal(Kind::KeyDelivery, KEYEXPR, b"x").unwrap();
        msg[1] = 0;
        assert_eq!(
            rx.open(KEYEXPR, &mut msg),
            Err(OpenError::Protection(Kind::KeyDelivery))
        );
        let mut msg = tx.seal(Kind::EstopSignal, KEYEXPR, b"x").unwrap();
        msg[1] = FLAG_ENCRYPTED;
        assert_eq!(
            rx.open(KEYEXPR, &mut msg),
            Err(OpenError::Protection(Kind::EstopSignal))
        );
    }

    #[test]
    fn rejects_a_configured_kind_at_the_wrong_security() {
        let key = || Key::from_bytes([7; 32]);
        let mut sign = SealSender::new(1, key(), KindSet::ALL, Security::Mac);
        let mut seal = SealSender::new(1, key(), KindSet::ALL, Security::Seal);
        let mut want_seal = SealReceiver::new(1, key(), KindSet::ALL, Security::Seal);
        let mut want_sign = SealReceiver::new(1, key(), KindSet::ALL, Security::Mac);
        for kind in [
            Kind::ActionChunk,
            Kind::Sample,
            Kind::Applied,
            Kind::LockstepRequest,
            Kind::LockstepReply,
        ] {
            let mut clear = sign.seal(kind, KEYEXPR, b"x").unwrap();
            assert_eq!(
                want_seal.open(KEYEXPR, &mut clear),
                Err(OpenError::Protection(kind))
            );
            let mut sealed = seal.seal(kind, KEYEXPR, b"x").unwrap();
            assert_eq!(
                want_sign.open(KEYEXPR, &mut sealed),
                Err(OpenError::Protection(kind))
            );
        }
    }

    #[test]
    fn rejects_a_kind_outside_the_keys_scope() {
        let key = || Key::from_bytes([7; 32]);
        let mut tx = SealSender::new(1, key(), KindSet::PAIRING, Security::Seal);
        assert_eq!(
            tx.seal(Kind::CtlRequest, KEYEXPR, b"x"),
            Err(SealError::WrongKind(Kind::CtlRequest))
        );
        let mut any = SealSender::new(1, key(), KindSet::ALL, Security::Mac);
        let mut rx = SealReceiver::new(
            1,
            key(),
            KindSet::of(&[Kind::Sample, Kind::Applied]),
            Security::Mac,
        );
        let mut msg = any.seal(Kind::ActionChunk, KEYEXPR, b"x").unwrap();
        assert_eq!(
            rx.open(KEYEXPR, &mut msg),
            Err(OpenError::WrongKind(Kind::ActionChunk))
        );
        let mut msg = any.seal(Kind::Applied, KEYEXPR, b"x").unwrap();
        assert!(rx.open(KEYEXPR, &mut msg).is_ok());
        assert_eq!(
            KindSet::of_const(&[8, 9]),
            KindSet::of(&[Kind::Sample, Kind::Applied])
        );
        assert_eq!(KindSet::of_const(&[0, 22, 8]), KindSet::of(&[Kind::Sample]));
    }

    #[test]
    fn rejects_the_wrong_key() {
        for security in [Security::Mac, Security::Seal] {
            let mut tx = SealSender::new(42, Key::from_bytes([7; 32]), KindSet::ALL, security);
            let mut rx = SealReceiver::new(42, Key::from_bytes([8; 32]), KindSet::ALL, security);
            let mut msg = tx.seal(Kind::Sample, KEYEXPR, b"x").unwrap();
            assert_eq!(rx.open(KEYEXPR, &mut msg), Err(OpenError::Auth));
            let mut other = SealReceiver::new(43, Key::from_bytes([7; 32]), KindSet::ALL, security);
            let mut msg = tx.seal(Kind::Sample, KEYEXPR, b"x").unwrap();
            assert_eq!(other.open(KEYEXPR, &mut msg), Err(OpenError::WrongKey(42)));
        }
    }

    #[test]
    fn rejects_the_wrong_key_expression() {
        for security in [Security::Mac, Security::Seal] {
            let (mut tx, mut rx) = pair(security);
            let msg = tx.seal(Kind::Sample, KEYEXPR, b"x").unwrap();
            for other in [
                "rlmesh/v2/acme/s/demo/p/arm/ctX",
                "",
                "rlmesh/v2/acme/s/demo/p/arm/ctl/",
            ] {
                assert_eq!(
                    rx.open(other, &mut msg.clone()),
                    Err(OpenError::Auth),
                    "{other}"
                );
            }
            assert!(rx.open(KEYEXPR, &mut msg.clone()).is_ok());
        }
    }

    #[test]
    fn rejects_any_tampered_byte() {
        for (kind, security) in [
            (Kind::Sample, Security::Mac),
            (Kind::Sample, Security::Seal),
            (Kind::CtlReply, Security::Mac),
        ] {
            let (mut tx, mut rx) = pair(security);
            let msg = tx.seal(kind, KEYEXPR, b"body!").unwrap();
            for at in 7..msg.len() {
                let mut bad = msg.clone();
                bad[at] ^= 0x10;
                assert_eq!(
                    rx.open(KEYEXPR, &mut bad),
                    Err(OpenError::Auth),
                    "byte {at}"
                );
            }
            let mut bad = msg.clone();
            bad[2] = if kind == Kind::Sample {
                Kind::Applied
            } else {
                Kind::KeyDelivery
            }
            .as_u8();
            assert_eq!(rx.open(KEYEXPR, &mut bad), Err(OpenError::Auth));
            let mut bad = msg.clone();
            bad[3] ^= 1;
            assert_eq!(rx.open(KEYEXPR, &mut bad), Err(OpenError::WrongKey(43)));
            assert!(rx.open(KEYEXPR, &mut msg.clone()).is_ok());
        }
    }

    #[test]
    fn rejects_replays() {
        let (mut tx, mut rx) = pair(Security::Mac);
        let msgs: Vec<Vec<u8>> = (0..70)
            .map(|_| tx.seal(Kind::Sample, KEYEXPR, b"s").unwrap())
            .collect();
        assert!(rx.open(KEYEXPR, &mut msgs[3].clone()).is_ok());
        assert!(rx.open(KEYEXPR, &mut msgs[1].clone()).is_ok());
        assert_eq!(
            rx.open(KEYEXPR, &mut msgs[1].clone()),
            Err(Replayed(2).into())
        );
        assert!(rx.open(KEYEXPR, &mut msgs[69].clone()).is_ok());
        assert!(rx.open(KEYEXPR, &mut msgs[5].clone()).is_ok());
        assert_eq!(
            rx.open(KEYEXPR, &mut msgs[4].clone()),
            Err(Replayed(5).into())
        );
        let mut applied = tx.seal(Kind::Applied, KEYEXPR, b"a").unwrap();
        assert!(rx.open(KEYEXPR, &mut applied).is_ok());
    }

    #[test]
    fn a_forgery_does_not_move_the_window() {
        let (mut tx, mut rx) = pair(Security::Mac);
        let mut far = tx.seal(Kind::Sample, KEYEXPR, b"x").unwrap();
        far[7..15].copy_from_slice(&1000u64.to_le_bytes());
        assert_eq!(rx.open(KEYEXPR, &mut far), Err(OpenError::Auth));
        let mut next = tx.seal(Kind::Sample, KEYEXPR, b"y").unwrap();
        assert!(rx.open(KEYEXPR, &mut next).is_ok());
    }

    #[test]
    fn seq_exhaustion_stops_the_flow() {
        let (mut tx, mut rx) = pair(Security::Mac);
        tx.set_next(Kind::Sample, u64::MAX);
        let mut last = tx.seal(Kind::Sample, KEYEXPR, b"x").unwrap();
        assert_eq!(Header::parse(&last).unwrap().seq, u64::MAX);
        assert!(rx.open(KEYEXPR, &mut last).is_ok());
        assert_eq!(
            tx.seal(Kind::Sample, KEYEXPR, b"x"),
            Err(SealError::SeqExhausted(Kind::Sample))
        );
        let mut out = vec![9];
        assert!(tx.seal_to(Kind::Sample, KEYEXPR, b"x", &mut out).is_err());
        assert_eq!(out, [9], "unchanged on error");
        assert!(tx.seal(Kind::Applied, KEYEXPR, b"x").is_ok());
    }

    #[test]
    fn rejects_a_key_expression_over_lp_max() {
        let (mut tx, mut rx) = pair(Security::Seal);
        let long = "k".repeat(super::super::lp::LP_MAX + 1);
        assert_eq!(
            tx.seal(Kind::Sample, &long, b"x"),
            Err(SealError::KeyExprTooLong)
        );
        let mut msg = tx.seal(Kind::Sample, KEYEXPR, b"x").unwrap();
        assert_eq!(rx.open(&long, &mut msg), Err(OpenError::KeyExprTooLong));
        assert_eq!(Header::parse(&msg).unwrap().seq, 1);
    }

    fn cut<'a>(msg: &'a [u8], cuts: &[usize]) -> Vec<&'a [u8]> {
        let mut segments = Vec::new();
        let mut at = 0;
        for cut in cuts {
            segments.push(&msg[at..*cut]);
            at = *cut;
        }
        segments.push(&msg[at..]);
        segments
    }

    fn open_segments(
        rx: &mut SealReceiver,
        segments: &[&[u8]],
    ) -> Result<(Header, Vec<u8>), OpenError> {
        let msg = SegmentBuf::new(segments);
        let opening = rx.begin_parsed(Header::parse_segments(&msg)?)?;
        let body = match opening.finish_segments(KEYEXPR, &msg)? {
            Body::Clear(mut body) => body.copy_to_bytes(body.remaining()),
            Body::Decrypted(body) => body,
        };
        rx.commit(opening.header())?;
        Ok((*opening.header(), body.to_vec()))
    }

    #[test]
    fn a_message_sealed_in_segments_is_the_bytes_of_one_sealed_in_one_buffer() {
        let shared = Bytes::from(vec![9u8; 5000]);
        for security in [Security::Mac, Security::Seal] {
            let (mut joined, _) = pair(security);
            let (mut split, mut rx) = pair(security);
            for body in [&[][..], b"small", &[shared.as_ref(), b"tail"].concat()] {
                let want = joined.seal(Kind::Sample, KEYEXPR, body).unwrap();
                let segments = split
                    .begin(Kind::Sample)
                    .unwrap()
                    .finish_segments(KEYEXPR, |out| {
                        for part in body.chunks(5000) {
                            if part.len() == 5000 {
                                out.put(shared.clone());
                            } else {
                                out.put_slice(part);
                            }
                        }
                    })
                    .unwrap();
                assert_eq!(segments.concat(), want, "{security:?} {}", body.len());
                assert!(segments.iter().all(|segment| !segment.is_empty()));

                let uncopied = segments.iter().any(|s| s.as_ptr() == shared.as_ptr());
                assert_eq!(
                    uncopied,
                    security == Security::Mac && body.len() >= 5000,
                    "only an integrity-only body is left where it lies"
                );
                let parts: Vec<&[u8]> = segments.iter().map(|s| s.as_ref()).collect();
                assert_eq!(open_segments(&mut rx, &parts).unwrap().1, body);
            }
        }
    }

    #[test]
    fn a_message_opens_from_segments_cut_anywhere() {
        for security in [Security::Mac, Security::Seal] {
            let (mut tx, mut rx) = pair(security);
            let body: Vec<u8> = (0..40).collect();
            let len = OVERHEAD + body.len();
            let cuts = (0..=len).map(|at| vec![at]).chain([
                vec![],
                vec![3, 3, 20],
                vec![14, 15, 16, len - 17, len - 16, len - 1],
            ]);
            for (n, cuts) in cuts.enumerate() {
                let msg = tx.seal(Kind::Sample, KEYEXPR, &body).unwrap();
                let (header, opened) = open_segments(&mut rx, &cut(&msg, &cuts)).unwrap();
                assert_eq!(opened, body, "{security:?} cut at {cuts:?}");
                assert_eq!(header.seq, n as u64 + 1);
                assert!(matches!(
                    open_segments(&mut rx, &cut(&msg, &cuts)),
                    Err(OpenError::Replayed(_))
                ));
            }
        }
    }

    #[test]
    fn segments_with_any_changed_byte_never_open() {
        for security in [Security::Mac, Security::Seal] {
            let (mut tx, mut rx) = pair(security);
            let good = tx
                .seal(Kind::Sample, KEYEXPR, b"twenty bytes of body")
                .unwrap();
            for at in 0..good.len() {
                let mut msg = good.clone();
                msg[at] ^= 1;
                let mut cuts = [at, good.len() / 2];
                cuts.sort_unstable();
                let opened = open_segments(&mut rx, &cut(&msg, &cuts));
                assert!(opened.is_err(), "{security:?} byte {at}");
                if at >= HEADER_LEN {
                    assert_eq!(opened, Err(OpenError::Auth), "{security:?} byte {at}");
                }
            }
            let mut wrong_key =
                SealReceiver::new(42, Key::from_bytes([8; 32]), KindSet::ALL, security);
            assert_eq!(
                open_segments(&mut wrong_key, &[&good]),
                Err(OpenError::Auth)
            );
            let whole = [&good[..]];
            let opening = rx.begin(&good).unwrap();
            assert!(matches!(
                opening.finish_segments("another/key", &SegmentBuf::new(&whole)),
                Err(OpenError::Auth)
            ));
            assert!(open_segments(&mut rx, &[&good]).is_ok());
        }
    }

    #[test]
    fn segments_that_are_short_or_another_message_are_refused() {
        let (mut tx, mut rx) = pair(Security::Mac);
        let first = tx.seal(Kind::Sample, KEYEXPR, b"one").unwrap();
        let second = tx.seal(Kind::Sample, KEYEXPR, b"two").unwrap();
        assert_eq!(
            open_segments(&mut rx, &cut(&first[..OVERHEAD - 1], &[4])),
            Err(OpenError::Truncated)
        );
        assert_eq!(open_segments(&mut rx, &[]), Err(OpenError::Truncated));
        let opening = rx.begin(&first).unwrap();
        let other = [&second[..]];
        assert!(matches!(
            opening.finish_segments(KEYEXPR, &SegmentBuf::new(&other)),
            Err(OpenError::Auth)
        ));
    }
}
