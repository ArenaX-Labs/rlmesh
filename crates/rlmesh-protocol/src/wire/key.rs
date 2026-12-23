#[allow(unused_imports)]
use crate::prelude::*;

use zeroize::Zeroize;

pub use crate::crypto::Security;
use crate::wire::ids::{ChannelId, LeaseToken, ParticipantId};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum KeyPurpose {
    /// `k_cmd`: chunks under one token to one robot, for parts of one transport priority.
    Command,
    /// `k_stream`: one part's samples and `_applied` entries.
    Stream,
    /// `k_estop`: one participant generation's e-stop signals.
    Estop,
}

impl KeyPurpose {
    /// It belongs to a slot that outlives a key, rather than to a token or generation.
    pub fn rotates(self) -> bool {
        matches!(self, Self::Stream)
    }
}

/// Wiped on drop and never printed.
#[derive(Clone, PartialEq, Eq)]
pub struct KeyBytes(pub [u8; 32]);

impl Drop for KeyBytes {
    fn drop(&mut self) {
        self.0.zeroize();
    }
}

impl core::fmt::Debug for KeyBytes {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("KeyBytes(..)")
    }
}

/// A receiver uses it only for its purpose, on the paths its scope names, from that sender
/// generation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IssuedKey {
    /// One counter per host instance, never reused.
    pub key_id: u32,
    pub purpose: KeyPurpose,
    /// `None`: the host.
    pub sender: Option<ParticipantId>,
    pub robot: Option<ParticipantId>,
    pub channels: Vec<ChannelId>,
    /// A command key's.
    pub token: LeaseToken,
    /// Rises per slot of a rotating key; 0 for a fixed one.
    pub version: u32,
    pub key: KeyBytes,
    /// The recipient sends under it.
    pub send: bool,
    pub security: Security,
    /// The sender's (0 for a host-sent key).
    pub generation: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KeyDelivery {
    /// Install these, or switch one already held to sending.
    pub keys: Vec<IssuedKey>,
    /// Drop these and, for a rotating key, every older version of its slot.
    pub retire_through: Vec<u32>,
}

impl KeyDelivery {
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty() && self.retire_through.is_empty()
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KeysAck {
    pub installed: Vec<u32>,
    pub sending: Vec<u32>,
    pub retired: Vec<u32>,
}

impl KeysAck {
    pub fn is_empty(&self) -> bool {
        self.installed.is_empty() && self.sending.is_empty() && self.retired.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_delivery_or_ack_with_anything_in_it_is_not_empty() {
        assert!(KeyDelivery::default().is_empty() && KeysAck::default().is_empty());
        assert!(
            !KeyDelivery {
                retire_through: vec![3],
                ..KeyDelivery::default()
            }
            .is_empty()
        );
        for ack in [
            KeysAck {
                installed: vec![1],
                ..KeysAck::default()
            },
            KeysAck {
                sending: vec![1],
                ..KeysAck::default()
            },
            KeysAck {
                retired: vec![1],
                ..KeysAck::default()
            },
        ] {
            assert!(!ack.is_empty(), "{ack:?}");
        }
    }
}
