//! The tag of an integrity-only message held in several buffers: ChaCha20-Poly1305 over an
//! empty plaintext whose AAD is the buffers in order, without joining them.

use chacha20::ChaCha20;
use chacha20::cipher::{KeyIvInit, StreamCipher};
use poly1305::Poly1305;
use poly1305::universal_hash::{KeyInit, UniversalHash};
use zeroize::Zeroize;

const BLOCK: usize = 16;
// Poly1305's wide backends take four blocks at a time, and only from a state that holds no
// block of an unfinished four: every piece fed before the last is a whole number of these.
const GROUP: usize = 4 * BLOCK;

pub(super) struct Mac {
    mac: Poly1305,
    held: [u8; GROUP],
    holds: usize,
    len: u64,
}

impl Mac {
    pub(super) fn new(key: &[u8; 32], nonce: &[u8; 12]) -> Self {
        let mut mac_key = poly1305::Key::default();
        ChaCha20::new(key.into(), nonce.into()).apply_keystream(&mut mac_key);
        let mac = Poly1305::new(&mac_key);
        mac_key.zeroize();
        Self {
            mac,
            held: [0; GROUP],
            holds: 0,
            len: 0,
        }
    }

    pub(super) fn update(&mut self, mut part: &[u8]) {
        self.len += part.len() as u64;
        if self.holds > 0 {
            let take = (GROUP - self.holds).min(part.len());
            self.held[self.holds..self.holds + take].copy_from_slice(&part[..take]);
            self.holds += take;
            part = &part[take..];
            if self.holds < GROUP {
                return;
            }
            self.mac.update_padded(&self.held);
            self.holds = 0;
        }
        let (whole, rest) = part.split_at(part.len() - part.len() % GROUP);
        if !whole.is_empty() {
            self.mac.update_padded(whole);
        }
        self.held[..rest.len()].copy_from_slice(rest);
        self.holds = rest.len();
    }

    pub(super) fn finish(mut self) -> [u8; BLOCK] {
        if self.holds > 0 {
            self.mac.update_padded(&self.held[..self.holds]);
        }
        let mut lengths = [0u8; BLOCK];
        lengths[..8].copy_from_slice(&self.len.to_le_bytes());
        self.mac.update_padded(&lengths);
        self.mac.finalize().into()
    }
}

#[cfg(test)]
mod tests {
    use chacha20poly1305::aead::{AeadInPlace, KeyInit};
    use chacha20poly1305::{ChaCha20Poly1305, Nonce};

    use super::*;
    use crate::prelude::*;

    fn aead_tag(key: &[u8; 32], nonce: &[u8; 12], aad: &[u8]) -> [u8; BLOCK] {
        ChaCha20Poly1305::new(key.into())
            .encrypt_in_place_detached(Nonce::from_slice(nonce), aad, &mut [])
            .expect("a tag")
            .into()
    }

    fn bytes(len: usize, salt: usize) -> Vec<u8> {
        (0..len).map(|i| (i * 31 + salt * 7 + 3) as u8).collect()
    }

    #[test]
    fn the_tag_over_parts_is_the_aead_tag_over_their_concatenation() {
        let (key, nonce) = ([7u8; 32], [9u8; 12]);
        for len in [0, 1, 15, 16, 17, 31, 32, 33, 255, 256, 257, 1000, 70_000] {
            let whole = bytes(len, len);
            let want = aead_tag(&key, &nonce, &whole);
            for cuts in [
                vec![],
                vec![0],
                vec![len],
                vec![len / 2],
                vec![1.min(len), len / 3, len / 3, len.saturating_sub(1)],
                vec![15.min(len), 17.min(len), 31.min(len)],
                (0..len.min(40)).collect(),
            ] {
                let mut mac = Mac::new(&key, &nonce);
                let mut at = 0;
                for cut in &cuts {
                    let cut = (*cut).max(at);
                    mac.update(&whole[at..cut]);
                    at = cut;
                }
                mac.update(&whole[at..]);
                assert_eq!(mac.finish(), want, "{len} bytes cut at {cuts:?}");
            }
        }
    }

    #[test]
    fn the_tag_is_the_aead_tag_however_many_buffers_hold_the_bytes() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move |below: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % below.max(1) as u64) as usize
        };
        let (mut cases, mut empty, mut single) = (0, 0, 0);
        for len in (0..=400).chain([1023, 1024, 1025, 4096, 49_143, 49_152, 65_535, 200_001]) {
            let key = [next(256) as u8; 32];
            let mut nonce = [0u8; 12];
            nonce[4..].copy_from_slice(&(next(usize::MAX) as u64).to_le_bytes());
            let whole: Vec<u8> = (0..len).map(|_| next(256) as u8).collect();
            let want = aead_tag(&key, &nonce, &whole);
            for round in 0..12 {
                let mut mac = Mac::new(&key, &nonce);
                let mut at = 0;
                while at < len {
                    let step = match next(4) {
                        0 => 0,
                        1 => 1,
                        2 => next(40),
                        _ => next(len / (round + 1) + 2),
                    }
                    .min(len - at);
                    empty += usize::from(step == 0);
                    single += usize::from(step == 1);
                    mac.update(&whole[at..at + step]);
                    at += step;
                }
                if next(2) == 0 {
                    mac.update(&[]);
                }
                assert_eq!(mac.finish(), want, "{len} bytes, round {round}");
                cases += 1;
            }
        }
        assert!(cases > 4000 && empty > 1000 && single > 1000);
    }

    #[test]
    fn the_tag_is_the_aead_tag_around_every_block_and_group_edge() {
        let (key, nonce) = ([3u8; 32], [5u8; 12]);
        let edges = [0, 1, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65];
        let lengths = || {
            edges
                .into_iter()
                .chain([79, 80, 81, 127, 128, 129, 191, 192, 193, 255, 256, 257])
        };
        let mut cases = 0;
        for prefix in lengths() {
            for body in lengths().chain([4 * 64 + 17, 1000, 49_143]) {
                let whole = bytes(prefix + body, prefix + 3 * body);
                let want = aead_tag(&key, &nonce, &whole);
                for inside in edges {
                    let cut = (prefix + inside).min(whole.len());
                    let mut mac = Mac::new(&key, &nonce);
                    mac.update(&whole[..prefix]);
                    mac.update(&whole[prefix..cut]);
                    mac.update(&whole[cut..]);
                    assert_eq!(
                        mac.finish(),
                        want,
                        "a {prefix}-byte prefix, a {body}-byte body cut {inside} bytes in"
                    );
                    cases += 1;
                }
                let mut mac = Mac::new(&key, &nonce);
                for piece in whole.chunks(63) {
                    mac.update(piece);
                }
                assert_eq!(
                    mac.finish(),
                    want,
                    "{prefix} + {body} bytes in 63-byte pieces"
                );
            }
        }
        assert!(cases > 10_000);
    }

    #[test]
    fn the_tag_depends_on_the_key_the_nonce_and_every_byte() {
        let (key, nonce) = ([7u8; 32], [9u8; 12]);
        let tag = |key: &[u8; 32], nonce: &[u8; 12], parts: &[&[u8]]| {
            let mut mac = Mac::new(key, nonce);
            for part in parts {
                mac.update(part);
            }
            mac.finish()
        };
        let whole = bytes(100, 1);
        let want = tag(&key, &nonce, &[&whole[..40], &whole[40..]]);
        assert_eq!(want, aead_tag(&key, &nonce, &whole));
        assert_ne!(tag(&[8u8; 32], &nonce, &[&whole]), want);
        assert_ne!(tag(&key, &[1u8; 12], &[&whole]), want);
        assert_ne!(tag(&key, &nonce, &[&whole[..99]]), want);
        assert_ne!(tag(&key, &nonce, &[&whole, &[0]]), want);
        for flipped in [0, 39, 40, 99] {
            let mut other = whole.clone();
            other[flipped] ^= 1;
            assert_ne!(tag(&key, &nonce, &[&other]), want, "byte {flipped}");
        }
    }
}
