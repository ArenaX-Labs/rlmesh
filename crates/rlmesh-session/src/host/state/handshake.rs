//! Handshakes: a candidate's keys, and the generation taking effect on its `Attach`.

use core::time::Duration;
use std::sync::{Arc, Mutex};

use crate::wire::codec;
use crate::wire::{CtlError, CtlStatus, Role};
use rlmesh_protocol::auth::issuer::Joining;
use tracing::{debug, info, warn};

use crate::authority::Identity;
use crate::host::peer::{Peer, Peers};
use crate::host::state::{HostState, Output, PeerSeal, QueryId};

const CANDIDATE_TTL: Duration = Duration::from_secs(10);

impl HostState {
    pub(super) fn on_handshake(&mut self, query: QueryId, payload: Option<Vec<u8>>) {
        let now = self.now();
        let answer = payload
            .ok_or_else(|| CtlError::new(CtlStatus::InvalidRequest, "a handshake without msg 1"))
            .and_then(|payload| {
                codec::decode_handshake_request(&payload)
                    .map_err(|err| CtlError::new(CtlStatus::InvalidRequest, err))
            })
            .and_then(|request| {
                self.auth.handshake(
                    &mut *self.rng,
                    &self.config.identity,
                    &request,
                    &self.authority.config().access,
                )
            });
        let reply = match answer {
            Ok((msg2, candidate)) => {
                debug!(participant = %candidate.participant, generation = candidate.generation, "handshake");
                let ttl = i64::try_from(CANDIDATE_TTL.as_nanos()).unwrap_or(i64::MAX);
                let seal = PeerSeal::new(candidate);
                let key_id = seal.key_id();
                let peer = Arc::new(Peer {
                    participant: seal.participant().clone(),
                    identity: Identity {
                        device: seal.device().to_owned(),
                        generation: seal.generation(),
                    },
                    created_ns: now,
                    seal,
                    requests: Mutex::default(),
                    report: Mutex::default(),
                });
                if let Ok(mut peers) = self.peers.write() {
                    let Peers { by_key, current } = &mut *peers;
                    by_key.retain(|_, p| {
                        current
                            .get(&p.participant)
                            .is_some_and(|c| Arc::ptr_eq(c, p))
                            || now.saturating_sub(p.created_ns) < ttl
                    });
                    by_key.insert(key_id, peer);
                }
                Ok(msg2)
            }
            Err(err) => {
                info!(status = ?err.status, "handshake refused: {}", err.message);
                Err(err)
            }
        };
        self.reply(query, codec::encode_handshake_reply(&reply));
    }

    pub(super) fn take_effect(&mut self, peer: &Arc<Peer>) {
        let Identity { device, generation } = &peer.identity;
        self.auth
            .take_effect(&peer.participant, device, *generation);
        let now = self.now();
        let robot = self
            .authority
            .participant(&peer.participant)
            .is_some_and(|p| p.has_role(Role::Embodiment));
        let joining = Joining {
            participant: &peer.participant,
            generation: *generation,
            device,
            robot,
        };
        match self.auth.issuer().attach(
            &mut *self.rng,
            joining,
            &self.authority.config().access,
            now,
        ) {
            Ok(failed) => self.failed.extend(failed),
            Err((failed, err)) => {
                self.failed.extend(failed);
                warn!(participant = %peer.participant, %err, "keys");
            }
        }
        if let Ok(mut peers) = self.peers.write() {
            peers.by_key.retain(|_, p| {
                p.participant != peer.participant || p.identity.generation >= *generation
            });
            peers.current.insert(peer.participant.clone(), peer.clone());
        }
        // Ahead of the Attach's reply: the hot paths know this generation before its participant does.
        self.out.push(Output::Peer(peer.seal.clone()));
    }
}
