use std::sync::{Arc, Mutex};

use rlmesh_protocol::auth::Candidate;
use rlmesh_protocol::crypto::{Kind, OpenError, Opened, SealError, SealReceiver, SealSender};

use crate::host::lock;
use crate::wire::ParticipantId;

#[derive(Clone)]
pub(in crate::host) struct PeerSeal(Arc<Inner>);

struct Inner {
    participant: ParticipantId,
    device: String,
    generation: u32,
    key_id: u32,
    up: Mutex<SealReceiver>,
    down: Mutex<SealSender>,
}

impl PeerSeal {
    pub(in crate::host::state) fn new(candidate: Candidate) -> Self {
        Self(Arc::new(Inner {
            participant: candidate.participant,
            device: candidate.device,
            generation: candidate.generation,
            key_id: candidate.up_key_id,
            up: Mutex::new(candidate.up),
            down: Mutex::new(candidate.down),
        }))
    }

    #[cfg(test)]
    pub(in crate::host) fn fake(participant: &str, generation: u32, key_id: u32) -> Self {
        use rlmesh_protocol::crypto::{Key, KindSet, Security};
        let key = || Key::from_bytes([0; 32]);
        Self::new(Candidate {
            participant: ParticipantId::new(participant).expect("id"),
            device: "dev".into(),
            generation,
            up_key_id: key_id,
            up: SealReceiver::new(key_id, key(), KindSet::ALL, Security::Seal),
            down: SealSender::new(key_id, key(), KindSet::ALL, Security::Seal),
        })
    }

    pub(in crate::host) fn participant(&self) -> &ParticipantId {
        &self.0.participant
    }

    pub(in crate::host) fn device(&self) -> &str {
        &self.0.device
    }

    pub(in crate::host) fn generation(&self) -> u32 {
        self.0.generation
    }

    pub(in crate::host) fn key_id(&self) -> u32 {
        self.0.key_id
    }

    pub(in crate::host) fn open<'m>(
        &self,
        keyexpr: &str,
        msg: &'m mut [u8],
    ) -> Result<Opened<'m>, OpenError> {
        lock(&self.0.up).open(keyexpr, msg)
    }

    pub(in crate::host) fn seal(
        &self,
        kind: Kind,
        keyexpr: &str,
        body: &[u8],
    ) -> Result<Vec<u8>, SealError> {
        lock(&self.0.down).seal(kind, keyexpr, body)
    }

    /// Builds, seals and sends under `k_down`'s lock: one kind's seq reaches the wire in order.
    pub(in crate::host) fn seal_send<R>(
        &self,
        kind: Kind,
        keyexpr: &str,
        make: impl FnOnce() -> Vec<u8>,
        send: impl FnOnce(Vec<u8>) -> R,
    ) -> Result<R, SealError> {
        let mut down = lock(&self.0.down);
        let sealed = down.seal(kind, keyexpr, &make())?;
        Ok(send(sealed))
    }
}

impl core::fmt::Debug for PeerSeal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PeerSeal")
            .field("participant", &self.0.participant)
            .field("generation", &self.0.generation)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use rlmesh_protocol::crypto::{Key, KindSet, Security};

    use super::*;

    const UP: [u8; 32] = [1; 32];
    const DOWN: [u8; 32] = [2; 32];

    fn peer(down_kinds: KindSet) -> PeerSeal {
        PeerSeal::new(Candidate {
            participant: ParticipantId::new("operator").expect("id"),
            device: "dev".into(),
            generation: 3,
            up_key_id: 7,
            up: SealReceiver::new(7, Key::from_bytes(UP), KindSet::ALL, Security::Seal),
            down: SealSender::new(8, Key::from_bytes(DOWN), down_kinds, Security::Seal),
        })
    }

    #[test]
    fn every_clone_seals_on_one_seq_counter_and_opens_through_one_replay_window() {
        let seal = peer(KindSet::ALL);
        let other = seal.clone();
        let mut link_up = SealSender::new(7, Key::from_bytes(UP), KindSet::ALL, Security::Seal);
        let mut link_down =
            SealReceiver::new(8, Key::from_bytes(DOWN), KindSet::ALL, Security::Seal);

        let mut first = seal.seal(Kind::CtlReply, "k", b"one").expect("sealed");
        let mut second = other
            .seal_send(Kind::CtlReply, "k", || b"two".to_vec(), |sealed| sealed)
            .expect("sealed");
        let first = link_down.open("k", &mut first).expect("opens");
        assert_eq!((first.header.seq, first.body), (1, &b"one"[..]));
        let second = link_down.open("k", &mut second).expect("opens");
        assert_eq!((second.header.seq, second.body), (2, &b"two"[..]));

        let mut request = link_up.seal(Kind::CtlRequest, "k", b"req").expect("sealed");
        let mut replay = request.clone();
        let opened = seal.open("k", &mut request).expect("opens");
        assert_eq!(opened.body, b"req");
        assert!(
            matches!(other.open("k", &mut replay), Err(OpenError::Replayed(_))),
            "a replay through a clone"
        );
    }

    #[test]
    fn seal_send_sends_nothing_when_the_seal_fails() {
        let seal = peer(KindSet::of(&[Kind::CtlReply]));
        let mut sent = false;
        let result = seal.seal_send(Kind::HeartbeatEcho, "k", Vec::new, |_| sent = true);
        assert_eq!(result, Err(SealError::WrongKind(Kind::HeartbeatEcho)));
        assert!(!sent);
    }
}
