//! The experimental hybrid suite's KEM: ML-KEM-768 (FIPS 203) under snow's `hfs` tokens, with
//! every draw of randomness taken from the caller's [`Rng`] before the handshake starts.
//!
//! The initiator draws its 32-byte ephemeral and the 64-byte ML-KEM seed (`d ‖ z`); the
//! responder draws its ephemeral and the 32-byte encapsulation message `m`, which its KEM uses
//! once. snow's `Kem::encapsulate` takes no RNG, hence the carried message.

use alloc::collections::VecDeque;
use core::cell::Cell;
use core::sync::atomic::{AtomicBool, Ordering};

use ml_kem::kem::{Decapsulate, KeyExport};
use ml_kem::ml_kem_768::{Ciphertext, DecapsulationKey, EncapsulationKey};
use ml_kem::{B32, Seed};
use snow::params::{
    BaseChoice, CipherChoice, DHChoice, HandshakeChoice, HashChoice, KemChoice, NoiseParams,
};
use snow::types::{Kem, Random};
use zeroize::{Zeroize, Zeroizing};

use super::{Ephemeral, Resolver};
use crate::crypto::Rng;
use crate::crypto::handshake::HandshakeError;
use crate::prelude::*;

/// An ML-KEM-768 encapsulation key's length.
pub(crate) const PUBLIC_LEN: usize = 1184;
/// An ML-KEM-768 ciphertext's length.
pub(crate) const CIPHERTEXT_LEN: usize = 1088;
const SECRET_LEN: usize = 32;

/// The KEM randomness of one side.
pub(crate) enum KemCoins {
    /// The initiator's key-generation seed `d ‖ z`.
    Seed(Zeroizing<[u8; 64]>),
    /// The responder's encapsulation message `m`.
    Message(Zeroizing<[u8; 32]>),
}

impl KemCoins {
    pub(crate) fn draw(initiator: bool, rng: &mut dyn Rng) -> Result<Self, HandshakeError> {
        if initiator {
            let mut seed = Zeroizing::new([0u8; 64]);
            rng.fill_bytes(&mut seed[..])
                .map_err(|_| HandshakeError::Rng)?;
            Ok(Self::Seed(seed))
        } else {
            let mut m = Zeroizing::new([0u8; 32]);
            rng.fill_bytes(&mut m[..])
                .map_err(|_| HandshakeError::Rng)?;
            Ok(Self::Message(m))
        }
    }
}

/// snow's RNG for one hybrid handshake: the pre-drawn values, each served once and only for a
/// request of exactly its length.
struct Draws(VecDeque<Zeroizing<Vec<u8>>>);

impl Random for Draws {
    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), snow::Error> {
        match self.0.pop_front() {
            Some(next) if next.len() == dest.len() => {
                dest.copy_from_slice(&next);
                Ok(())
            }
            _ => {
                self.0.clear();
                Err(snow::Error::Rng)
            }
        }
    }
}

/// ML-KEM-768 as snow's [`Kem`]. A failed key generation leaves no decapsulation key, so the
/// handshake fails when msg 2 arrives; an encapsulation runs at most once.
struct MlKem768 {
    dk: Option<Box<DecapsulationKey>>,
    public: Box<[u8; PUBLIC_LEN]>,
    message: Option<Zeroizing<[u8; 32]>>,
    used: AtomicBool,
}

impl MlKem768 {
    fn new(message: Option<Zeroizing<[u8; 32]>>) -> Self {
        Self {
            dk: None,
            public: Box::new([0; PUBLIC_LEN]),
            message,
            used: AtomicBool::new(false),
        }
    }
}

impl Kem for MlKem768 {
    fn name(&self) -> &'static str {
        "MLKEM768"
    }
    fn pub_len(&self) -> usize {
        PUBLIC_LEN
    }
    fn ciphertext_len(&self) -> usize {
        CIPHERTEXT_LEN
    }
    fn shared_secret_len(&self) -> usize {
        SECRET_LEN
    }
    fn generate(&mut self, rng: &mut dyn Random) {
        let mut seed = Zeroizing::new([0u8; 64]);
        if rng.try_fill_bytes(&mut seed[..]).is_err() {
            self.dk = None;
            return;
        }
        let mut array = Seed::default();
        array.copy_from_slice(&seed[..]);
        let dk = DecapsulationKey::from_seed(array);
        array.zeroize();
        self.public
            .copy_from_slice(&dk.encapsulation_key().to_bytes());
        self.dk = Some(Box::new(dk));
    }
    fn pubkey(&self) -> &[u8] {
        &self.public[..]
    }
    fn encapsulate(
        &self,
        pubkey: &[u8],
        shared_secret_out: &mut [u8],
        ciphertext_out: &mut [u8],
    ) -> Result<(usize, usize), snow::Error> {
        if self.used.swap(true, Ordering::SeqCst) {
            return Err(snow::Error::Kem);
        }
        let message = self.message.as_ref().ok_or(snow::Error::Kem)?;
        let key = pubkey
            .try_into()
            .ok()
            .and_then(|key| EncapsulationKey::new(key).ok())
            .ok_or(snow::Error::Kem)?;
        let mut m = B32::default();
        m.copy_from_slice(&message[..]);
        let (ciphertext, mut secret) = key.encapsulate_deterministic(&m);
        m.zeroize();
        let (ss, ct) = (
            shared_secret_out.get_mut(..SECRET_LEN),
            ciphertext_out.get_mut(..CIPHERTEXT_LEN),
        );
        let (Some(ss), Some(ct)) = (ss, ct) else {
            secret.zeroize();
            return Err(snow::Error::Kem);
        };
        ss.copy_from_slice(&secret);
        ct.copy_from_slice(&ciphertext);
        secret.zeroize();
        Ok((SECRET_LEN, CIPHERTEXT_LEN))
    }
    fn decapsulate(
        &self,
        ciphertext: &[u8],
        shared_secret_out: &mut [u8],
    ) -> Result<usize, snow::Error> {
        let dk = self.dk.as_ref().ok_or(snow::Error::Kem)?;
        let ciphertext = Ciphertext::try_from(ciphertext).map_err(|_| snow::Error::Kem)?;
        let mut secret = dk.decapsulate(&ciphertext);
        let out = shared_secret_out
            .get_mut(..SECRET_LEN)
            .ok_or(snow::Error::Kem)?;
        out.copy_from_slice(&secret);
        secret.zeroize();
        Ok(SECRET_LEN)
    }
}

/// The suite's Noise parameters: the name hashed into the handshake is `name`, truthful; the
/// KEM tag only tells snow to ask the resolver for the suite's KEM.
pub(crate) fn params(name: &str) -> Result<NoiseParams, HandshakeError> {
    let handshake: HandshakeChoice = "IKhfs".parse().map_err(|_| HandshakeError::Internal)?;
    Ok(NoiseParams::new(
        name.into(),
        BaseChoice::Noise,
        handshake,
        DHChoice::Curve25519,
        Some(KemChoice::Kyber1024),
        CipherChoice::ChaChaPoly,
        HashChoice::Blake2s,
    ))
}

pub(crate) fn builder(
    name: &str,
    ephemeral: Ephemeral,
    coins: KemCoins,
) -> Result<snow::Builder<'static>, HandshakeError> {
    let mut draws = VecDeque::new();
    draws.push_back(Zeroizing::new(ephemeral.0.to_vec()));
    let message = match coins {
        KemCoins::Seed(seed) => {
            draws.push_back(Zeroizing::new(seed.to_vec()));
            None
        }
        KemCoins::Message(m) => Some(m),
    };
    let resolver = Resolver {
        rng: Cell::new(Some(Box::new(Draws(draws)))),
        kem: Cell::new(Some(Box::new(MlKem768::new(message)))),
    };
    Ok(snow::Builder::with_resolver(
        params(name)?,
        Box::new(resolver),
    ))
}

#[cfg(test)]
mod tests;
