//! Each participant generation's keys, and the heartbeat and report
//! callbacks that open them off the host task.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use crate::wire::codec;
use crate::wire::{Epoch, HeartbeatEcho, ParticipantId, ParticipantReport, SessionKeys};
use rlmesh_protocol::auth::RequestWindow;
use rlmesh_protocol::crypto::Kind;
use tokio::sync::mpsc;
use tracing::{debug, warn};
use zenoh::Wait;

use crate::authority::Identity;
use crate::clock::Clock;
use crate::host::state::PeerSeal;

pub(super) struct Peer {
    pub(super) participant: ParticipantId,
    pub(super) identity: Identity,
    pub(super) created_ns: i64,
    pub(super) seal: PeerSeal,
    pub(super) requests: Mutex<RequestWindow<Vec<u8>>>,
    pub(super) report: Mutex<Option<ParticipantReport>>,
}

#[derive(Default)]
pub(super) struct Peers {
    pub(super) by_key: HashMap<u32, Arc<Peer>>,
    pub(super) current: HashMap<ParticipantId, Arc<Peer>>,
}

pub(super) type SharedPeers = Arc<RwLock<Peers>>;

/// The participant generations in effect, as the host core last published them.
#[derive(Clone, Default)]
pub(super) struct Seals(Arc<RwLock<InEffect>>);

#[derive(Default)]
struct InEffect {
    current: HashMap<ParticipantId, PeerSeal>,
    by_key: HashMap<u32, PeerSeal>,
}

impl Seals {
    pub(super) fn set(&self, seal: PeerSeal) {
        let Ok(mut seals) = self.0.write() else {
            return;
        };
        let InEffect { current, by_key } = &mut *seals;
        if let Some(old) = current.get(seal.participant()) {
            if old.generation() > seal.generation() {
                return;
            }
            by_key.remove(&old.key_id());
        }
        by_key.insert(seal.key_id(), seal.clone());
        current.insert(seal.participant().clone(), seal);
    }

    pub(super) fn retire(&self, participant: &ParticipantId, generation: u32) {
        let Ok(mut seals) = self.0.write() else {
            return;
        };
        let InEffect { current, by_key } = &mut *seals;
        if current
            .get(participant)
            .is_some_and(|s| s.generation() == generation)
            && let Some(seal) = current.remove(participant)
        {
            by_key.remove(&seal.key_id());
        }
    }

    pub(super) fn current(&self, id: &ParticipantId) -> Option<PeerSeal> {
        self.0.read().ok()?.current.get(id).cloned()
    }

    pub(super) fn by_key(&self, key_id: u32) -> Option<PeerSeal> {
        self.0.read().ok()?.by_key.get(&key_id).cloned()
    }
}

/// Each participant's heartbeat-echo publisher, with the generation it was declared for.
pub(super) type Echoes =
    Arc<RwLock<HashMap<ParticipantId, (u32, Arc<zenoh::pubsub::Publisher<'static>>)>>>;

pub(super) type ReportTx = mpsc::Sender<(ParticipantId, u32, ParticipantReport)>;

pub(super) fn on_report_sample(
    keys: &SessionKeys,
    seals: &Seals,
    queue: &ReportTx,
    sample: &zenoh::sample::Sample,
) {
    let key = sample.key_expr().as_str();
    let Some(id) = keys.participant_of(key) else {
        return;
    };
    let Some(seal) = seals.current(&id) else {
        return;
    };
    let mut bytes = sample.payload().to_bytes().into_owned();
    let report = match seal.open(&keys.report(&id), &mut bytes) {
        Ok(opened) if opened.header.kind == Kind::ParticipantReport => {
            codec::decode_report(opened.body)
        }
        Ok(_) => return,
        Err(err) => {
            debug!(%id, %err, "report dropped");
            return;
        }
    };
    match report {
        Ok(report) if report.participant == id => {
            if queue.try_send((id, seal.generation(), report)).is_err() {
                warn!("host overloaded: report dropped");
            }
        }
        Ok(_) => warn!(%id, "report key and body disagree"),
        Err(err) => debug!(%id, %err, "undecodable report"),
    }
}

type HeartbeatTx = mpsc::Sender<(ParticipantId, crate::wire::Heartbeat, i64)>;

/// What the heartbeat callback opens heartbeats with, echoes them on and queues them to.
pub(super) struct HeartbeatSink {
    pub(super) keys: SessionKeys,
    pub(super) clock: Arc<dyn Clock>,
    pub(super) epoch: Arc<AtomicU64>,
    pub(super) seals: Seals,
    pub(super) echoes: Echoes,
    pub(super) queue: HeartbeatTx,
}

pub(super) fn on_heartbeat_sample(sink: &HeartbeatSink, sample: &zenoh::sample::Sample, t2: i64) {
    let HeartbeatSink {
        keys,
        clock,
        epoch,
        seals,
        echoes,
        queue,
    } = sink;
    let Some(id) = keys.participant_of(sample.key_expr().as_str()) else {
        return;
    };
    let Some(seal) = seals.current(&id) else {
        return;
    };
    let mut bytes = sample.payload().to_bytes().into_owned();
    let heartbeat = match seal.open(&keys.heartbeat(&id), &mut bytes) {
        Ok(opened) => codec::decode_heartbeat(opened.body),
        Err(err) => {
            debug!(%id, %err, "heartbeat dropped");
            return;
        }
    };
    let heartbeat = match heartbeat {
        Ok(hb) if hb.participant == id => hb,
        Ok(hb) => {
            warn!(%id, body = %hb.participant, "heartbeat key and body disagree");
            return;
        }
        Err(err) => {
            warn!(%id, %err, "undecodable heartbeat");
            return;
        }
    };
    let echo = echoes.read().ok().and_then(|echoes| {
        echoes
            .get(&id)
            .filter(|(generation, _)| *generation == seal.generation())
            .map(|(_, publisher)| publisher.clone())
    });
    if let Some(publisher) = echo {
        let sent = seal
            .seal_send(
                Kind::HeartbeatEcho,
                &keys.heartbeat_echo(&id),
                || {
                    codec::encode_echo(&HeartbeatEcho {
                        seq: heartbeat.seq,
                        t1_ns: heartbeat.t1_ns,
                        t2_ns: t2,
                        // t3 is read under the lock: waiting for it is the host's hold time, never network time.
                        t3_ns: clock.now_ns(),
                        epoch: Epoch(epoch.load(Ordering::Relaxed)),
                    })
                },
                |sealed| publisher.put(sealed).wait(),
            )
            .map_err(|err| err.to_string())
            .and_then(|put| put.map_err(|err| err.to_string()));
        if let Err(err) = sent {
            warn!(%id, %err, "heartbeat echo failed");
        }
    }
    if queue.try_send((id, heartbeat, t2)).is_err() {
        warn!("host overloaded: heartbeat dropped");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pid(name: &str) -> ParticipantId {
        ParticipantId::new(name).expect("id")
    }

    fn held(seal: Option<PeerSeal>) -> Option<(u32, u32)> {
        seal.map(|s| (s.generation(), s.key_id()))
    }

    #[test]
    fn a_key_is_found_only_while_its_generation_is_in_effect() {
        let seals = Seals::default();
        assert!(held(seals.by_key(10)).is_none());
        seals.set(PeerSeal::fake("twin", 1, 10));
        seals.set(PeerSeal::fake("other", 2, 20));
        assert_eq!(held(seals.by_key(10)), Some((1, 10)));
        assert_eq!(held(seals.current(&pid("twin"))), Some((1, 10)));
        assert_eq!(held(seals.by_key(20)), Some((2, 20)));
        assert!(held(seals.by_key(30)).is_none());

        seals.retire(&pid("twin"), 1);
        assert!(held(seals.by_key(10)).is_none());
        assert!(held(seals.current(&pid("twin"))).is_none());
        assert_eq!(held(seals.current(&pid("other"))), Some((2, 20)));
    }

    #[test]
    fn a_newer_generation_replaces_the_older_ones_key_and_an_older_one_is_ignored() {
        let seals = Seals::default();
        seals.set(PeerSeal::fake("twin", 1, 10));
        seals.set(PeerSeal::fake("twin", 3, 30));
        assert!(held(seals.by_key(10)).is_none(), "the superseded key");
        assert_eq!(held(seals.by_key(30)), Some((3, 30)));
        assert_eq!(held(seals.current(&pid("twin"))), Some((3, 30)));

        seals.set(PeerSeal::fake("twin", 2, 20));
        assert!(held(seals.by_key(20)).is_none(), "an older generation");
        assert_eq!(held(seals.by_key(30)), Some((3, 30)));
        assert_eq!(held(seals.current(&pid("twin"))), Some((3, 30)));
    }

    #[test]
    fn retiring_a_generation_not_in_effect_changes_nothing() {
        let seals = Seals::default();
        seals.set(PeerSeal::fake("twin", 1, 10));
        seals.set(PeerSeal::fake("twin", 3, 30));
        for (who, generation) in [("twin", 1), ("twin", 2), ("other", 3)] {
            seals.retire(&pid(who), generation);
            assert_eq!(held(seals.by_key(30)), Some((3, 30)), "{who} {generation}");
            assert_eq!(
                held(seals.current(&pid("twin"))),
                Some((3, 30)),
                "{who} {generation}"
            );
        }
    }
}
