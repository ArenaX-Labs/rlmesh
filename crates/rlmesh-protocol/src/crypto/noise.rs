//! snow, with the caller's randomness and key types that wipe themselves.
//!
//! The one ephemeral key per handshake is drawn from the caller's [`Rng`] and served once. The
//! DH refuses an all-zero result, so a low-order static or ephemeral key fails the handshake.

use core::cell::Cell;

use chacha20poly1305::aead::{AeadInPlace, KeyInit};
use chacha20poly1305::{ChaCha20Poly1305, Tag};
use snow::params::{CipherChoice, DHChoice, HashChoice, NoiseParams};
use snow::resolvers::{CryptoResolver, DefaultResolver};
use snow::types::{Cipher, Dh, Hash, Random};
use x25519_dalek::{PublicKey, StaticSecret};
use zeroize::{Zeroize, Zeroizing};

use super::handshake::HandshakeError;
use super::suite::Suite;
use super::{Key, Rng};
use crate::prelude::*;

pub(crate) const MAX_MESSAGE: usize = 65_535;
const TAG_LEN: usize = 16;

pub(crate) struct Ephemeral(Zeroizing<[u8; 32]>);

impl Ephemeral {
    pub(crate) fn draw(rng: &mut dyn Rng) -> Result<Self, HandshakeError> {
        let mut out = Self(Zeroizing::new([0; 32]));
        rng.fill_bytes(&mut out.0[..])
            .map_err(|_| HandshakeError::Rng)?;
        Ok(out)
    }
}

struct Once {
    bytes: [u8; 32],
    live: bool,
}

impl Random for Once {
    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), snow::Error> {
        if !self.live || dest.len() != self.bytes.len() {
            return Err(snow::Error::Rng);
        }
        dest.copy_from_slice(&self.bytes);
        self.bytes.zeroize();
        self.live = false;
        Ok(())
    }
}

impl Drop for Once {
    fn drop(&mut self) {
        self.bytes.zeroize();
    }
}

struct Resolver {
    rng: Cell<Option<Box<dyn Random>>>,
    #[cfg(feature = "x25519-mlkem768-experimental")]
    kem: Cell<Option<Box<dyn snow::types::Kem>>>,
}

impl Resolver {
    fn new(rng: Box<dyn Random>) -> Self {
        Self {
            rng: Cell::new(Some(rng)),
            #[cfg(feature = "x25519-mlkem768-experimental")]
            kem: Cell::new(None),
        }
    }
}

impl CryptoResolver for Resolver {
    fn resolve_rng(&self) -> Option<Box<dyn Random>> {
        // Taken on the first resolve: a second RNG never repeats the draw.
        self.rng.take()
    }
    #[cfg(feature = "x25519-mlkem768-experimental")]
    fn resolve_kem(&self, choice: &snow::params::KemChoice) -> Option<Box<dyn snow::types::Kem>> {
        // snow's `KemChoice` has one value, `Kyber1024`: only the key by which it asks for the
        // suite's KEM, never hashed or sent. The KEM is ML-KEM-768, and the hashed name says so.
        matches!(choice, snow::params::KemChoice::Kyber1024)
            .then(|| self.kem.take())
            .flatten()
    }
    fn resolve_dh(&self, choice: &DHChoice) -> Option<Box<dyn Dh>> {
        matches!(choice, DHChoice::Curve25519).then(|| Box::new(X25519::default()) as Box<dyn Dh>)
    }
    fn resolve_hash(&self, choice: &HashChoice) -> Option<Box<dyn Hash>> {
        DefaultResolver.resolve_hash(choice)
    }
    fn resolve_cipher(&self, choice: &CipherChoice) -> Option<Box<dyn Cipher>> {
        matches!(choice, CipherChoice::ChaChaPoly)
            .then(|| Box::new(ChaChaPoly::default()) as Box<dyn Cipher>)
    }
}

#[derive(Default)]
struct X25519 {
    secret: Option<StaticSecret>,
    public: [u8; 32],
}

impl X25519 {
    fn install(&mut self, private: &mut [u8; 32]) {
        let secret = StaticSecret::from(*private);
        private.zeroize();
        self.public = super::x25519_public(&secret);
        self.secret = Some(secret);
    }
}

impl Dh for X25519 {
    fn name(&self) -> &'static str {
        "25519"
    }
    fn pub_len(&self) -> usize {
        32
    }
    fn priv_len(&self) -> usize {
        32
    }
    fn set(&mut self, privkey: &[u8]) {
        let mut private = Zeroizing::new([0u8; 32]);
        let n = privkey.len().min(32);
        private[..n].copy_from_slice(&privkey[..n]);
        self.install(&mut private);
    }
    fn generate(&mut self, rng: &mut dyn Random) -> Result<(), snow::Error> {
        let mut private = Zeroizing::new([0u8; 32]);
        rng.try_fill_bytes(&mut private[..])?;
        self.install(&mut private);
        Ok(())
    }
    fn pubkey(&self) -> &[u8] {
        &self.public
    }
    fn privkey(&self) -> &[u8] {
        self.secret.as_ref().map_or(&[], |s| s.as_bytes())
    }
    fn dh(&self, pubkey: &[u8], out: &mut [u8]) -> Result<(), snow::Error> {
        let secret = self.secret.as_ref().ok_or(snow::Error::Dh)?;
        let remote: [u8; 32] = pubkey
            .get(..32)
            .and_then(|k| k.try_into().ok())
            .ok_or(snow::Error::Dh)?;
        let shared = secret.diffie_hellman(&PublicKey::from(remote));
        if !shared.was_contributory() {
            return Err(snow::Error::Dh);
        }
        out.get_mut(..32)
            .ok_or(snow::Error::Dh)?
            .copy_from_slice(shared.as_bytes());
        Ok(())
    }
}

struct ChaChaPoly(ChaCha20Poly1305);

impl Default for ChaChaPoly {
    fn default() -> Self {
        Self(ChaCha20Poly1305::new(&[0u8; 32].into()))
    }
}

fn noise_nonce(n: u64) -> chacha20poly1305::Nonce {
    let mut nonce = [0u8; 12];
    nonce[4..].copy_from_slice(&n.to_le_bytes());
    nonce.into()
}

impl Cipher for ChaChaPoly {
    fn name(&self) -> &'static str {
        "ChaChaPoly"
    }
    fn set(&mut self, key: &[u8; 32]) {
        self.0 = ChaCha20Poly1305::new(key.into());
    }
    fn encrypt(&self, nonce: u64, authtext: &[u8], plaintext: &[u8], out: &mut [u8]) -> usize {
        let len = plaintext.len();
        out[..len].copy_from_slice(plaintext);
        let tag = self
            .0
            .encrypt_in_place_detached(&noise_nonce(nonce), authtext, &mut out[..len])
            .unwrap_or_else(|_| unreachable!("a Noise message is far below the AEAD's limit"));
        out[len..len + TAG_LEN].copy_from_slice(&tag);
        len + TAG_LEN
    }
    fn decrypt(
        &self,
        nonce: u64,
        authtext: &[u8],
        ciphertext: &[u8],
        out: &mut [u8],
    ) -> Result<usize, snow::Error> {
        let len = ciphertext
            .len()
            .checked_sub(TAG_LEN)
            .ok_or(snow::Error::Decrypt)?;
        let body = out.get_mut(..len).ok_or(snow::Error::Decrypt)?;
        body.copy_from_slice(&ciphertext[..len]);
        let tag = Tag::clone_from_slice(&ciphertext[len..]);
        self.0
            .decrypt_in_place_detached(&noise_nonce(nonce), authtext, body, &tag)
            .map_err(|_| snow::Error::Decrypt)?;
        Ok(len)
    }
}

pub(crate) fn builder(
    pattern: &str,
    ephemeral: &Ephemeral,
) -> Result<snow::Builder<'static>, HandshakeError> {
    let params: NoiseParams = pattern.parse().map_err(|_| HandshakeError::Internal)?;
    let mut once = Box::new(Once {
        bytes: [0; 32],
        live: true,
    });
    once.bytes.copy_from_slice(&ephemeral.0[..]);
    let resolver = Box::new(Resolver::new(once));
    Ok(snow::Builder::with_resolver(params, resolver))
}

/// The randomness one side of a suite's handshake uses, drawn from the caller's [`Rng`] before
/// the handshake starts, each draw served once.
pub(crate) struct Coins {
    ephemeral: Ephemeral,
    #[cfg(feature = "x25519-mlkem768-experimental")]
    kem: Option<hybrid::KemCoins>,
}

impl Coins {
    pub(crate) fn draw(
        suite: Suite,
        initiator: bool,
        rng: &mut dyn Rng,
    ) -> Result<Self, HandshakeError> {
        let _ = initiator;
        let ephemeral = Ephemeral::draw(rng)?;
        match suite {
            Suite::Classical => Ok(Self {
                ephemeral,
                #[cfg(feature = "x25519-mlkem768-experimental")]
                kem: None,
            }),
            #[cfg(feature = "x25519-mlkem768-experimental")]
            Suite::HybridMlKem768Experimental => Ok(Self {
                ephemeral,
                kem: Some(hybrid::KemCoins::draw(initiator, rng)?),
            }),
        }
    }
}

pub(crate) fn suite_builder(
    suite: Suite,
    coins: Coins,
) -> Result<snow::Builder<'static>, HandshakeError> {
    match suite {
        Suite::Classical => builder(suite.noise(), &coins.ephemeral),
        #[cfg(feature = "x25519-mlkem768-experimental")]
        Suite::HybridMlKem768Experimental => {
            let kem = coins.kem.ok_or(HandshakeError::Internal)?;
            hybrid::builder(suite.noise(), coins.ephemeral, kem)
        }
    }
}

#[cfg(feature = "x25519-mlkem768-experimental")]
mod hybrid;

pub(crate) fn write(
    hs: &mut snow::HandshakeState,
    payload: &[u8],
    overhead: usize,
) -> Result<Vec<u8>, HandshakeError> {
    if payload.len() + overhead > MAX_MESSAGE {
        return Err(HandshakeError::PayloadTooLong);
    }
    // snow wants room for a payload tag even before there is a key.
    let mut out = vec![0u8; payload.len() + overhead + TAG_LEN];
    let n = hs.write_message(payload, &mut out).map_err(map)?;
    out.truncate(n);
    Ok(out)
}

pub(crate) fn read(hs: &mut snow::HandshakeState, msg: &[u8]) -> Result<Vec<u8>, HandshakeError> {
    if msg.len() > MAX_MESSAGE {
        return Err(HandshakeError::Malformed);
    }
    let mut payload = vec![0u8; msg.len()];
    let n = hs.read_message(msg, &mut payload).map_err(map)?;
    payload.truncate(n);
    Ok(payload)
}

pub(crate) fn read_empty(hs: &mut snow::HandshakeState, msg: &[u8]) -> Result<(), HandshakeError> {
    if read(hs, msg)?.is_empty() {
        Ok(())
    } else {
        Err(HandshakeError::UnexpectedPayload)
    }
}

pub(crate) fn hash(hs: &snow::HandshakeState) -> Result<[u8; 32], HandshakeError> {
    hs.get_handshake_hash()
        .try_into()
        .map_err(|_| HandshakeError::Internal)
}

pub(crate) fn remote_static(hs: &snow::HandshakeState) -> Result<[u8; 32], HandshakeError> {
    hs.get_remote_static()
        .and_then(|key| key.try_into().ok())
        .ok_or(HandshakeError::Internal)
}

pub(crate) fn split(hs: &mut snow::HandshakeState) -> (Key, Key) {
    let (mut first, mut second) = hs.dangerously_get_raw_split();
    let keys = (Key::from_bytes(first), Key::from_bytes(second));
    first.zeroize();
    second.zeroize();
    keys
}

fn map(error: snow::Error) -> HandshakeError {
    match error {
        snow::Error::Decrypt => HandshakeError::Rejected,
        snow::Error::Dh => HandshakeError::LowOrder,
        snow::Error::Input => HandshakeError::Malformed,
        snow::Error::Rng => HandshakeError::Rng,
        _ => HandshakeError::Internal,
    }
}

#[cfg(test)]
pub(crate) mod testing {
    use super::*;

    pub(crate) const MARKER: [u8; 32] = [0xee; 32];

    #[derive(Default)]
    struct Attacker {
        real: X25519,
        low: bool,
    }

    impl Dh for Attacker {
        fn name(&self) -> &'static str {
            "25519"
        }
        fn pub_len(&self) -> usize {
            32
        }
        fn priv_len(&self) -> usize {
            32
        }
        fn set(&mut self, privkey: &[u8]) {
            self.low = privkey == MARKER;
            self.real.set(privkey);
        }
        fn generate(&mut self, rng: &mut dyn Random) -> Result<(), snow::Error> {
            self.real.generate(rng)
        }
        fn pubkey(&self) -> &[u8] {
            if self.low {
                &[0; 32]
            } else {
                self.real.pubkey()
            }
        }
        fn privkey(&self) -> &[u8] {
            self.real.privkey()
        }
        fn dh(&self, pubkey: &[u8], out: &mut [u8]) -> Result<(), snow::Error> {
            if self.low {
                out[..32].fill(0);
                return Ok(());
            }
            self.real.dh(pubkey, out)
        }
    }

    struct AttackerResolver(Resolver);

    impl CryptoResolver for AttackerResolver {
        fn resolve_rng(&self) -> Option<Box<dyn Random>> {
            self.0.resolve_rng()
        }
        fn resolve_dh(&self, _: &DHChoice) -> Option<Box<dyn Dh>> {
            Some(Box::new(Attacker::default()))
        }
        fn resolve_hash(&self, choice: &HashChoice) -> Option<Box<dyn Hash>> {
            self.0.resolve_hash(choice)
        }
        fn resolve_cipher(&self, choice: &CipherChoice) -> Option<Box<dyn Cipher>> {
            self.0.resolve_cipher(choice)
        }
    }

    pub(crate) fn builder(pattern: &str, ephemeral: [u8; 32]) -> snow::Builder<'static> {
        let once = Box::new(Once {
            bytes: ephemeral,
            live: true,
        });
        let resolver = AttackerResolver(Resolver::new(once));
        snow::Builder::with_resolver(pattern.parse().unwrap(), Box::new(resolver))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rng_resolves_once() {
        let once = Box::new(Once {
            bytes: [7; 32],
            live: true,
        });
        let resolver = Resolver::new(once);
        let mut first = resolver.resolve_rng().unwrap();
        assert!(
            resolver.resolve_rng().is_none(),
            "a second resolve gets nothing"
        );
        let mut out = [0u8; 32];
        first.try_fill_bytes(&mut out).unwrap();
        assert_eq!(out, [7; 32]);
        assert!(
            first.try_fill_bytes(&mut out).is_err(),
            "and the one RNG draws once"
        );
    }

    #[test]
    fn x25519_refuses_low_order_points() {
        let mut dh = X25519::default();
        dh.set(&[1; 32]);
        let mut out = [0u8; 32];
        let mut one = [0u8; 32];
        one[0] = 1;
        for point in [[0u8; 32], one] {
            assert_eq!(dh.dh(&point, &mut out), Err(snow::Error::Dh));
        }
        let other = PublicKey::from(&StaticSecret::from([2; 32])).to_bytes();
        assert!(dh.dh(&other, &mut out).is_ok());
    }

    #[test]
    fn the_cipher_round_trips_and_rejects_a_bad_tag() {
        let mut c = ChaChaPoly::default();
        c.set(&[3; 32]);
        let mut sealed = [0u8; 21];
        assert_eq!(c.encrypt(5, b"ad", b"hello", &mut sealed), 21);
        let mut out = [0u8; 5];
        assert_eq!(c.decrypt(5, b"ad", &sealed, &mut out), Ok(5));
        assert_eq!(&out, b"hello");
        sealed[20] ^= 1;
        assert_eq!(
            c.decrypt(5, b"ad", &sealed, &mut out),
            Err(snow::Error::Decrypt)
        );
        assert_eq!(
            c.decrypt(5, b"ad", &sealed[..10], &mut out),
            Err(snow::Error::Decrypt)
        );
    }
}
