//! `ctl` requests: opening, dispatching and executing a verb, and its reply.

use core::time::Duration;
use std::collections::BTreeMap;
use std::sync::Arc;

use crate::wire::codec;
use crate::wire::{
    AuthoritySnapshot, Command, CtlError, CtlReply, CtlStatus, IssuedKey, Lease, ParticipantId,
    ViewReply,
};
use rlmesh_protocol::auth::Admit;
use rlmesh_protocol::crypto::Kind;
use rlmesh_protocol::crypto::sealed::Header;
use tracing::{debug, info, warn};

use crate::authority::{Applied as Accepted, Identity};
use crate::host::lock;
use crate::host::peer::Peer;
use crate::host::state::publish::asks_for_view;
use crate::host::state::{HostState, Io, Outcome, QueryId};

const UNSEALED: &str = "this session requires authenticated participants (feature auth.sealed): \
                        attach through the handshake with the session's address";

const KEEP_EVERY: Duration = Duration::from_secs(5);

const KEEP_LABEL_MAX: usize = 64;

impl HostState {
    fn open_ctl(&self, mut raw: Vec<u8>) -> Result<(Arc<Peer>, Vec<u8>), CtlError> {
        let unauthenticated = |why: String| CtlError::new(CtlStatus::Unauthenticated, why);
        let header = Header::parse(&raw).map_err(|_| unauthenticated(UNSEALED.into()))?;
        let peer = self
            .peers
            .read()
            .ok()
            .and_then(|p| p.by_key.get(&header.key_id).cloned())
            .ok_or_else(|| {
                unauthenticated(format!(
                    "key {} is unknown or superseded: attach again",
                    header.key_id
                ))
            })?;
        let body = peer
            .seal
            .open(&self.keys.ctl(), &mut raw)
            .map_err(|err| unauthenticated(format!("the request failed to open: {err}")))?
            .body
            .to_vec();
        Ok((peer, body))
    }

    pub(super) fn on_ctl(&mut self, query: QueryId, raw: Vec<u8>, io: &mut dyn Io) {
        let (peer, body) = match self.open_ctl(raw) {
            Ok(opened) => opened,
            Err(err) => {
                info!(status = ?err.status, "ctl refused: {}", err.message);
                let refusal = self.refusal(err, 0);
                self.reply(query, refusal);
                return;
            }
        };
        let request = match codec::decode_request(&body) {
            Ok(request) => request,
            Err(err) => {
                let invalid = CtlError::new(CtlStatus::InvalidRequest, err);
                info!(status = ?invalid.status, "ctl refused: {}", invalid.message);
                let encoded = if self.in_effect(&peer) {
                    self.answer(&peer.participant, Err(invalid), Vec::new(), Vec::new(), 0)
                } else {
                    self.refusal(invalid, 0)
                };
                self.seal_reply(query, &peer, &encoded);
                return;
            }
        };
        let request_id = request.request_id;
        let declares = matches!(request.command, Command::DeclareParts { .. });
        let admitted = match lock(&peer.requests).admit(request_id) {
            Admit::Done(reply) => Some(reply.clone()),
            Admit::Expired => Some(Vec::new()),
            Admit::Pending => None,
            Admit::Execute => None,
        };
        if admitted.is_none()
            && let Some(waiting) = self
                .waiting
                .values_mut()
                .find(|w| Arc::ptr_eq(&w.peer, &peer) && w.request.request_id == request_id)
        {
            waiting.queries.push(query);
            return;
        }
        let encoded = match admitted {
            Some(cached) if !cached.is_empty() => cached,
            Some(_) => {
                let expired = CtlError::new(
                    CtlStatus::Expired,
                    format!("request {request_id} is below the reply window: re-read the state"),
                );
                if self.in_effect(&peer) {
                    self.answer(
                        &peer.participant,
                        Err(expired),
                        Vec::new(),
                        Vec::new(),
                        request_id,
                    )
                } else {
                    self.refusal(expired, request_id)
                }
            }
            None => {
                let (result, leases, keys) = match self.execute(&peer, request, io) {
                    Outcome::Drop => {
                        self.discard(query);
                        return;
                    }
                    Outcome::Deferred(id) => {
                        lock(&peer.requests).begin(request_id);
                        match self.waiting.get_mut(&id) {
                            Some(waiting) => waiting.queries.push(query),
                            None => self.discard(query),
                        }
                        return;
                    }
                    Outcome::Reply(result, leases, keys) => (result, leases, keys),
                };
                let encoded = match result {
                    Err(err) if !self.in_effect(&peer) => self.refusal(err, request_id),
                    result => self.answer_with(
                        &peer.participant,
                        result,
                        (leases, keys),
                        request_id,
                        declares,
                    ),
                };
                lock(&peer.requests).complete(request_id, encoded.clone());
                encoded
            }
        };
        self.seal_reply(query, &peer, &encoded);
    }

    fn seal_reply(&mut self, query: QueryId, peer: &Arc<Peer>, encoded: &[u8]) {
        let sealed = peer.seal.seal(Kind::CtlReply, &self.keys.ctl(), encoded);
        match sealed {
            Ok(sealed) => self.reply(query, sealed),
            Err(err) => {
                warn!(participant = %peer.participant, %err, "reply not sealed");
                self.discard(query);
            }
        }
    }

    fn execute(
        &mut self,
        peer: &Arc<Peer>,
        request: crate::wire::Request,
        io: &mut dyn Io,
    ) -> Outcome {
        let now = self.now();
        if request.from != peer.participant {
            return Outcome::refused(CtlError::new(
                CtlStatus::Unauthenticated,
                format!(
                    "sealed under {}'s keys but sent as {}",
                    peer.participant, request.from
                ),
            ));
        }
        let in_effect = self.in_effect(peer);
        if !in_effect {
            if !matches!(request.command, Command::Attach { .. }) {
                return Outcome::Drop;
            }
            let Identity { device, generation } = &peer.identity;
            if let Err(err) = self
                .auth
                .may_take_effect(&peer.participant, device, *generation)
            {
                return Outcome::refused(err);
            }
        }
        debug!(from = %request.from, command = ?request.command, "ctl");
        let generation = peer.identity.generation;
        match &request.command {
            Command::KeysAck(ack) => {
                self.auth
                    .issuer()
                    .ack(&peer.participant, generation, ack, now);
            }
            Command::GetKeys => {
                let keys = self.auth.issuer().get_keys(
                    &peer.participant,
                    generation,
                    &self.authority.config().access,
                );
                return Outcome::Reply(Ok(()), Vec::new(), keys);
            }
            Command::GrantLease { .. } | Command::DeclareBinding { .. } => {
                return self.mint(peer, request, io);
            }
            Command::Keep { .. } => return self.keep(peer, request, now, io),
            _ => {}
        }
        let attaching = matches!(request.command, Command::Attach { .. });
        let result = self.authority.apply_from(request, &peer.identity, now);
        match result {
            Ok(Accepted { leases, events }) => {
                if !in_effect {
                    self.take_effect(peer);
                }
                self.record(events, io);
                let keys = if attaching {
                    let estop = self.auth.issuer().estop_key(&peer.participant, generation);
                    estop.into_iter().collect()
                } else {
                    Vec::new()
                };
                Outcome::Reply(Ok(()), leases, keys)
            }
            Err(err) => {
                info!(status = ?err.status, "ctl refused: {}", err.message);
                Outcome::refused(err)
            }
        }
    }

    fn keep(
        &mut self,
        peer: &Arc<Peer>,
        request: crate::wire::Request,
        now: i64,
        io: &mut dyn Io,
    ) -> Outcome {
        let Command::Keep { label } = &request.command else {
            return Outcome::Drop;
        };
        if !self.config.keep {
            return Outcome::refused(CtlError::new(
                CtlStatus::Unsupported,
                "this host records nothing to keep",
            ));
        }
        if label.len() > KEEP_LABEL_MAX {
            return Outcome::refused(CtlError::new(
                CtlStatus::InvalidRequest,
                format!("a Keep label has at most {KEEP_LABEL_MAX} bytes"),
            ));
        }
        let every = i64::try_from(KEEP_EVERY.as_nanos()).unwrap_or(i64::MAX);
        if self
            .last_keep
            .is_some_and(|t| now.saturating_sub(t) < every)
        {
            return Outcome::refused(CtlError::new(
                CtlStatus::NotReady,
                format!("kept less than {} s ago", KEEP_EVERY.as_secs()),
            ));
        }
        let label = label.clone();
        if let Err(err) = self.authority.apply_from(request, &peer.identity, now) {
            info!(status = ?err.status, "ctl refused: {}", err.message);
            return Outcome::refused(err);
        }
        self.last_keep = Some(now);
        match io.keep(&label) {
            Ok(dir) => {
                info!(by = %peer.participant, %dir, "recording kept");
                Outcome::Reply(Ok(()), Vec::new(), Vec::new())
            }
            Err(why) => {
                warn!(by = %peer.participant, %why, "recording not kept");
                Outcome::refused(CtlError::new(CtlStatus::NotReady, why))
            }
        }
    }

    fn in_effect(&self, peer: &Arc<Peer>) -> bool {
        self.peers
            .read()
            .ok()
            .and_then(|p| p.current.get(&peer.participant).cloned())
            .is_some_and(|current| Arc::ptr_eq(&current, peer))
    }

    fn refusal(&self, err: CtlError, request_id: u64) -> Vec<u8> {
        codec::encode_reply(&CtlReply {
            result: Err(err),
            state: header(self.snapshot()),
            leases: Vec::new(),
            request_id,
            keys: Vec::new(),
        })
    }

    pub(super) fn answer(
        &self,
        to: &ParticipantId,
        result: Result<(), CtlError>,
        leases: Vec<Lease>,
        keys: Vec<IssuedKey>,
        request_id: u64,
    ) -> Vec<u8> {
        self.answer_with(to, result, (leases, keys), request_id, false)
    }

    pub(super) fn answer_with(
        &self,
        to: &ParticipantId,
        result: Result<(), CtlError>,
        (leases, keys): (Vec<Lease>, Vec<IssuedKey>),
        request_id: u64,
        parts: bool,
    ) -> Vec<u8> {
        let state = self.snapshot();
        if asks_for_view(&state, to) {
            let view = result.is_ok().then(|| self.view_for(&state, to, parts));
            return codec::encode_view_reply(&ViewReply {
                result,
                view,
                leases,
                request_id,
                keys,
            });
        }
        codec::encode_reply(&CtlReply {
            result,
            state,
            leases,
            request_id,
            keys,
        })
    }
}

fn header(state: AuthoritySnapshot) -> AuthoritySnapshot {
    AuthoritySnapshot {
        roster: Vec::new(),
        leases: Vec::new(),
        clocks: Vec::new(),
        parts: Vec::new(),
        bindings: Vec::new(),
        contract: BTreeMap::new(),
        demands: Vec::new(),
        ended: Vec::new(),
        held: Vec::new(),
        ..state
    }
}
