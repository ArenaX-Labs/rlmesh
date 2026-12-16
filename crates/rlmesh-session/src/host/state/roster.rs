//! The participant generations the host core knows: candidates and the ones in effect.

use std::collections::HashMap;

use rlmesh_protocol::auth::RequestWindow;

use crate::authority::Identity;
use crate::host::state::PeerSeal;
use crate::wire::{ParticipantId, ParticipantReport};

pub(super) struct Peer {
    pub(super) seal: PeerSeal,
    pub(super) identity: Identity,
    pub(super) created_ns: i64,
    pub(super) requests: RequestWindow<Vec<u8>>,
    pub(super) report: Option<ParticipantReport>,
}

/// Every generation by its up key id, and the one in effect per participant.
#[derive(Default)]
pub(super) struct Roster {
    pub(super) by_key: HashMap<u32, Peer>,
    pub(super) current: HashMap<ParticipantId, u32>,
}

/// The generation a request was sealed under. Up key ids are never reused within a host
/// instance, so its key names it.
#[derive(Clone)]
pub(super) struct Speaker {
    pub(super) key: u32,
    pub(super) seal: PeerSeal,
    pub(super) identity: Identity,
}

impl Speaker {
    pub(super) fn participant(&self) -> &ParticipantId {
        self.seal.participant()
    }
}

impl Roster {
    /// Adds a candidate, first forgetting the candidates older than `ttl` that never took effect.
    pub(super) fn candidate(&mut self, peer: Peer, now: i64, ttl: i64) {
        let Self { by_key, current } = self;
        by_key.retain(|key, p| {
            current.get(p.seal.participant()) == Some(key) || now.saturating_sub(p.created_ns) < ttl
        });
        by_key.insert(peer.seal.key_id(), peer);
    }

    pub(super) fn speaker(&self, key: u32) -> Option<Speaker> {
        self.by_key.get(&key).map(|peer| Speaker {
            key,
            seal: peer.seal.clone(),
            identity: peer.identity.clone(),
        })
    }

    pub(super) fn in_effect(&self, speaker: &Speaker) -> bool {
        self.current.get(speaker.participant()) == Some(&speaker.key)
    }

    pub(super) fn current(&self, id: &ParticipantId) -> Option<&Peer> {
        self.by_key.get(self.current.get(id)?)
    }

    pub(super) fn current_mut(&mut self, id: &ParticipantId) -> Option<&mut Peer> {
        self.by_key.get_mut(self.current.get(id)?)
    }

    /// The speaker's request window, unless its generation was forgotten.
    pub(super) fn requests(&mut self, speaker: &Speaker) -> Option<&mut RequestWindow<Vec<u8>>> {
        self.by_key
            .get_mut(&speaker.key)
            .map(|peer| &mut peer.requests)
    }

    /// Puts the speaker's generation in effect, forgetting its participant's older ones.
    pub(super) fn take_effect(&mut self, speaker: &Speaker) {
        let participant = speaker.participant();
        let generation = speaker.identity.generation;
        self.by_key.retain(|_, p| {
            p.seal.participant() != participant || p.identity.generation >= generation
        });
        self.current.insert(participant.clone(), speaker.key);
    }

    /// Forgets `id`'s generation in effect: its generation, if it had one.
    pub(super) fn remove_current(&mut self, id: &ParticipantId) -> Option<u32> {
        let key = self.current.remove(id)?;
        self.by_key
            .remove(&key)
            .map(|peer| peer.identity.generation)
    }
}
