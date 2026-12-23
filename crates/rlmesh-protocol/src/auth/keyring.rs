//! A rotating key is installed only above every version seen for its slot and above the slot's
//! retire floor, so recovery never brings a retired one back.

use alloc::collections::{BTreeMap, BTreeSet};

use bytes::Bytes;

use crate::crypto::replay::Replayed;
use crate::crypto::sealed::{HEADER_LEN, Header, TAG_LEN};
use crate::crypto::{
    Key, Kind, KindSet, OpenError, Opening, ReplayWindow, SealError, SealReceiver, SealSender,
    Sealing,
};
use crate::prelude::*;
use crate::wire::codec;
use crate::wire::error::WireError;
use crate::wire::{
    ActionChunk, AuthorityView, ChannelId, EstopSignal, IssuedKey, KeyDelivery, KeyPurpose,
    KeysAck, LeaseToken, ParticipantId, Sample, Security,
};

/// How long a lease key waits for its token to appear in authority state.
pub const UNSEEN_TTL_NS: i64 = 4_000_000_000;

pub fn kinds(purpose: KeyPurpose) -> KindSet {
    match purpose {
        KeyPurpose::Command => KindSet::of(&[Kind::ActionChunk]),
        KeyPurpose::Stream => KindSet::of(&[Kind::Sample, Kind::Applied]),
        KeyPurpose::Estop => KindSet::of(&[Kind::EstopSignal]),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scope {
    pub key_id: u32,
    pub purpose: KeyPurpose,
    pub sender: Option<ParticipantId>,
    pub robot: Option<ParticipantId>,
    pub channels: Vec<ChannelId>,
    pub token: LeaseToken,
    pub version: u32,
    pub security: Security,
    pub generation: u32,
}

impl Scope {
    fn of(key: &IssuedKey) -> Self {
        Self {
            key_id: key.key_id,
            purpose: key.purpose,
            sender: key.sender.clone(),
            robot: key.robot.clone(),
            channels: key.channels.clone(),
            token: key.token,
            version: key.version,
            security: key.security,
            generation: key.generation,
        }
    }

    fn slot(&self) -> Slot {
        Slot {
            purpose: self.purpose,
            robot: self.robot.clone(),
            channels: self.channels.clone(),
        }
    }

    fn in_slot(&self, slot: &Slot) -> bool {
        self.purpose == slot.purpose && self.robot == slot.robot && self.channels == slot.channels
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Slot {
    purpose: KeyPurpose,
    robot: Option<ParticipantId>,
    channels: Vec<ChannelId>,
}

#[derive(Clone, Copy, Debug, Default)]
struct Mark {
    seen: u32,
    floor: u32,
}

struct Held {
    scope: Scope,
    key: Key,
    rx: SealReceiver,
    tx: Option<SealSender>,
    installed_ns: i64,
    live: bool,
    opened: bool,
}

#[derive(Debug, Default)]
pub struct StreamWindows {
    windows: BTreeMap<(u32, u8), ReplayWindow>,
    version: u32,
}

impl StreamWindows {
    fn check(&self, header: &Header) -> Result<(), Replayed> {
        self.windows
            .get(&(header.key_id, header.kind.as_u8()))
            .map_or(Ok(()), |w| w.check(header.seq))
    }

    /// True for the first message under a newer version: the sender restarted, so its `seq`s did
    /// too.
    pub fn commit(&mut self, header: &Header, version: u32) -> Result<bool, Replayed> {
        self.windows
            .entry((header.key_id, header.kind.as_u8()))
            .or_default()
            .insert(header.seq)?;
        let restarted = version > self.version && self.version > 0;
        if version > self.version {
            self.windows.retain(|(id, _), _| *id == header.key_id);
            self.version = version;
        }
        Ok(restarted)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum KeyError {
    /// Drop the message, and recover with `GetKeys` if the key should exist.
    #[error("key {0} is not held")]
    Unknown(u32),
    #[error("no key to send {0}")]
    NoKey(&'static str),
    #[error("outside its key's scope: {0}")]
    Scope(&'static str),
    #[error(transparent)]
    Open(#[from] OpenError),
    #[error(transparent)]
    Seal(#[from] SealError),
    #[error(transparent)]
    Wire(#[from] WireError),
}

#[derive(Default)]
pub struct Keyring {
    me: Option<ParticipantId>,
    generation: u32,
    held: BTreeMap<u32, Box<Held>>,
    marks: BTreeMap<Slot, Mark>,
    // Never installed again, so a late delivery or recovery reply cannot
    // restart their counters (a reused nonce) or replay windows.
    // TODO: grows by a few ids per lease for the life of a generation;
    // bound it if boards run sessions long enough to feel it.
    dropped_fixed: BTreeSet<u32>,
    observed: Option<(u64, i64)>,
}

impl core::fmt::Debug for Keyring {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Keyring")
            .field("me", &self.me)
            .field("generation", &self.generation)
            .field("held", &self.held.keys().collect::<Vec<_>>())
            .finish_non_exhaustive()
    }
}

impl Keyring {
    pub fn new(me: Option<ParticipantId>, generation: u32) -> Self {
        Self {
            me,
            generation,
            ..Self::default()
        }
    }

    pub fn apply(&mut self, delivery: &KeyDelivery, now_ns: i64) -> KeysAck {
        let mut ack = KeysAck::default();
        for key in &delivery.keys {
            if let Some(sending) = self.install(key, now_ns) {
                ack.installed.push(key.key_id);
                if sending {
                    ack.sending.push(key.key_id);
                }
            }
        }
        for id in &delivery.retire_through {
            self.retire(*id);
            ack.retired.push(*id);
        }
        ack
    }

    /// Switching a held key to sending keeps its counters and windows: restarting them would reuse
    /// a nonce. Never sends under a key whose sender is another participant or generation.
    pub fn install(&mut self, key: &IssuedKey, now_ns: i64) -> Option<bool> {
        if key.send && (key.sender != self.me || key.generation != self.generation) {
            return None;
        }
        if !key.purpose.rotates() && self.dropped_fixed.contains(&key.key_id) {
            return None;
        }
        if let Some(held) = self.held.get_mut(&key.key_id) {
            if held.scope != Scope::of(key) {
                return None;
            }
            if key.send && held.tx.is_none() {
                if !held.key.ct_eq(&Key::from_bytes(key.key.0)) {
                    return None;
                }
                held.tx = Some(SealSender::new(
                    key.key_id,
                    Key::from_bytes(key.key.0),
                    kinds(key.purpose),
                    key.security,
                ));
            }
            return Some(held.tx.is_some());
        }
        let scope = Scope::of(key);
        if key.purpose.rotates() {
            let mark = self.marks.entry(scope.slot()).or_default();
            if key.version <= mark.floor || key.version <= mark.seen {
                return None;
            }
            mark.seen = key.version;
        }
        let new = |bytes: [u8; 32]| Key::from_bytes(bytes);
        let tx = key
            .send
            .then(|| SealSender::new(key.key_id, new(key.key.0), kinds(key.purpose), key.security));
        self.held.insert(
            key.key_id,
            Box::new(Held {
                rx: SealReceiver::new(key.key_id, new(key.key.0), kinds(key.purpose), key.security),
                key: new(key.key.0),
                tx,
                installed_ns: now_ns,
                live: false,
                opened: false,
                scope,
            }),
        );
        Some(key.send)
    }

    /// With every older version of its slot, which recovery never reinstalls.
    pub fn retire(&mut self, key_id: u32) {
        let Some(held) = self.held.remove(&key_id) else {
            return;
        };
        if !held.scope.purpose.rotates() {
            self.dropped_fixed.insert(key_id);
        }
        if held.scope.purpose.rotates() {
            let slot = held.scope.slot();
            let mark = self.marks.entry(slot.clone()).or_default();
            mark.floor = mark.floor.max(held.scope.version);
            let floor = mark.floor;
            self.held
                .retain(|_, h| !(h.scope.in_slot(&slot) && h.scope.version <= floor));
        }
    }

    /// Drops lease keys whose token ended, and every key once a newer generation of this
    /// participant took over.
    pub fn observe(&mut self, snapshot: &impl AuthorityView, now_ns: i64) {
        let order = (snapshot.revision(), snapshot.host_ns());
        if self.observed.is_some_and(|last| order <= last) {
            return;
        }
        self.observed = Some(order);
        if let Some(me) = &self.me
            && snapshot.generation(me).is_some_and(|g| g > self.generation)
        {
            let dropped = &mut self.dropped_fixed;
            dropped.extend(
                self.held
                    .iter()
                    .filter(|(_, h)| !h.scope.purpose.rotates())
                    .map(|(id, _)| *id),
            );
            self.held.clear();
            return;
        }
        let leases = snapshot.leases();
        let dropped = &mut self.dropped_fixed;
        self.held.retain(|id, held| {
            if held.scope.purpose.rotates() {
                return true;
            }
            let current = if held.scope.purpose == KeyPurpose::Estop {
                let sender = held.scope.sender.as_ref();
                sender
                    .and_then(|s| snapshot.generation(s))
                    .is_some_and(|g| g == held.scope.generation)
            } else {
                leases.iter().any(|l| l.token == held.scope.token)
            };
            if current {
                held.live = true;
                return true;
            }
            let keep = !held.live && now_ns.saturating_sub(held.installed_ns) < UNSEEN_TTL_NS;
            if !keep {
                dropped.insert(*id);
            }
            keep
        });
    }

    pub fn holds(&self, key_id: u32) -> bool {
        self.held.contains_key(&key_id)
    }

    #[cfg(test)]
    pub(crate) fn scopes(&self) -> impl Iterator<Item = (&Scope, bool)> {
        self.held.values().map(|h| (&h.scope, h.tx.is_some()))
    }

    pub fn sends_stream(&self, channel: ChannelId) -> bool {
        self.held.values().any(|h| {
            h.tx.is_some()
                && h.scope.purpose == KeyPurpose::Stream
                && h.scope.channels.contains(&channel)
        })
    }

    fn sender(
        &mut self,
        kind: Kind,
        what: &'static str,
        pick: impl Fn(&Scope) -> bool,
    ) -> Result<Sealing, KeyError> {
        let mut best: Option<(u32, u32)> = None;
        for (id, held) in &self.held {
            if held.tx.is_some()
                && pick(&held.scope)
                && best.is_none_or(|(version, _)| held.scope.version > version)
            {
                best = Some((held.scope.version, *id));
            }
        }
        let (_, id) = best.ok_or(KeyError::NoKey(what))?;
        let tx = self
            .held
            .get_mut(&id)
            .and_then(|h| h.tx.as_mut())
            .ok_or(KeyError::NoKey(what))?;
        Ok(tx.begin(kind)?)
    }

    fn seal(
        &mut self,
        kind: Kind,
        keyexpr: &str,
        body: &[u8],
        what: &'static str,
        pick: impl Fn(&Scope) -> bool,
    ) -> Result<Vec<u8>, KeyError> {
        let sealing = self.sender(kind, what, pick)?;
        let mut out = Vec::with_capacity(crate::crypto::sealed::OVERHEAD + body.len());
        sealing.finish_to(keyexpr, body, &mut out)?;
        Ok(out)
    }

    fn opening(&self, msg: &[u8], kind: Kind) -> Result<(Opening, &Scope), KeyError> {
        let header = Header::parse(msg)?;
        if header.kind != kind {
            return Err(OpenError::WrongKind(kind).into());
        }
        let held = self
            .held
            .get(&header.key_id)
            .ok_or(KeyError::Unknown(header.key_id))?;
        Ok((held.rx.begin_parsed(header)?, &held.scope))
    }

    pub fn commit_open(&mut self, header: &Header) -> Result<(), KeyError> {
        let id = header.key_id;
        self.held
            .get_mut(&id)
            .ok_or(KeyError::Unknown(id))?
            .rx
            .commit(header)?;
        self.opened(header)
    }

    /// A rotating key's first verified message drops its older versions.
    pub fn opened(&mut self, header: &Header) -> Result<(), KeyError> {
        let id = header.key_id;
        let held = self.held.get_mut(&id).ok_or(KeyError::Unknown(id))?;
        if !held.opened {
            held.opened = true;
            if held.scope.purpose.rotates() {
                let (slot, version) = (held.scope.slot(), held.scope.version);
                let mark = self.marks.entry(slot.clone()).or_default();
                mark.floor = mark.floor.max(version.saturating_sub(1));
                self.held
                    .retain(|_, h| !(h.scope.in_slot(&slot) && h.scope.version < version));
            }
        }
        Ok(())
    }

    /// To seal without the caller's lock.
    pub fn begin_sample(&mut self, channel: ChannelId, applied: bool) -> Result<Sealing, KeyError> {
        let me = self.me.clone();
        let kind = if applied { Kind::Applied } else { Kind::Sample };
        self.sender(kind, "this stream", |s| {
            s.purpose == KeyPurpose::Stream && s.robot == me && s.channels.contains(&channel)
        })
    }

    /// To verify without the caller's lock. Each subscription keeps its own `windows`, so several
    /// to one stream each get every sample once.
    pub fn begin_open_stream(
        &self,
        msg: &[u8],
        robot: &ParticipantId,
        channel: ChannelId,
        applied: bool,
        windows: &StreamWindows,
    ) -> Result<(Opening, u32), KeyError> {
        let kind = if applied { Kind::Applied } else { Kind::Sample };
        let header = Header::parse(msg)?;
        if header.kind != kind {
            return Err(OpenError::WrongKind(kind).into());
        }
        let held = self
            .held
            .get(&header.key_id)
            .ok_or(KeyError::Unknown(header.key_id))?;
        let scope = &held.scope;
        if scope.purpose != KeyPurpose::Stream
            || scope.robot.as_ref() != Some(robot)
            || !scope.channels.contains(&channel)
        {
            return Err(KeyError::Scope("not this stream's key"));
        }
        windows.check(&header).map_err(OpenError::from)?;
        Ok((held.rx.begin_unwindowed(msg)?, scope.version))
    }

    pub fn seal_chunk(
        &mut self,
        keyexpr: &str,
        robot: &ParticipantId,
        chunk: &ActionChunk,
    ) -> Result<Vec<u8>, KeyError> {
        let body = codec::encode_chunk(chunk)?.to_vec();
        self.seal(Kind::ActionChunk, keyexpr, &body, "this chunk", |s| {
            s.purpose == KeyPurpose::Command
                && s.robot.as_ref() == Some(robot)
                && s.token == chunk.lease_token
                && s.channels.contains(&chunk.channel)
        })
    }

    /// The key's part, token and sender must match the chunk's.
    pub fn open_chunk(&mut self, keyexpr: &str, msg: Vec<u8>) -> Result<ActionChunk, KeyError> {
        let me = self.me.clone();
        let (body, scope) = self.open_body(keyexpr, msg, Kind::ActionChunk)?;
        let chunk = codec::decode_chunk(body)?;
        if scope.purpose != KeyPurpose::Command || scope.robot != me {
            return Err(KeyError::Scope("not a command key for this robot"));
        }
        if !scope.channels.contains(&chunk.channel)
            || scope.token != chunk.lease_token
            || scope.sender.as_ref() != Some(&chunk.source)
        {
            return Err(KeyError::Scope("the chunk's part, token or source"));
        }
        Ok(chunk)
    }

    pub fn seal_sample(
        &mut self,
        keyexpr: &str,
        sample: &Sample,
        applied: bool,
    ) -> Result<Vec<u8>, KeyError> {
        let me = self.me.clone();
        let body = codec::encode_sample(sample).to_vec();
        let kind = if applied { Kind::Applied } else { Kind::Sample };
        self.seal(kind, keyexpr, &body, "this stream", |s| {
            s.purpose == KeyPurpose::Stream && s.robot == me && s.channels.contains(&sample.channel)
        })
    }

    pub fn open_sample(
        &mut self,
        keyexpr: &str,
        msg: Vec<u8>,
        robot: &ParticipantId,
        applied: bool,
    ) -> Result<Sample, KeyError> {
        let kind = if applied { Kind::Applied } else { Kind::Sample };
        let (body, scope) = self.open_body(keyexpr, msg, kind)?;
        let sample = codec::decode_sample(body)?;
        if scope.purpose != KeyPurpose::Stream
            || scope.robot.as_ref() != Some(robot)
            || !scope.channels.contains(&sample.channel)
        {
            return Err(KeyError::Scope("not this robot's stream key"));
        }
        Ok(sample)
    }

    pub fn seal_estop(&mut self, keyexpr: &str, signal: &EstopSignal) -> Result<Vec<u8>, KeyError> {
        let (me, generation) = (self.me.clone(), self.generation);
        let body = codec::encode_estop_signal(signal);
        self.seal(Kind::EstopSignal, keyexpr, &body, "an e-stop signal", |s| {
            s.purpose == KeyPurpose::Estop && s.sender == me && s.generation == generation
        })
    }

    /// Only under the `k_estop` of `by`'s current generation.
    pub fn open_estop(
        &mut self,
        keyexpr: &str,
        msg: Vec<u8>,
        by: &ParticipantId,
    ) -> Result<EstopSignal, KeyError> {
        let (body, scope) = self.open_body(keyexpr, msg, Kind::EstopSignal)?;
        if scope.purpose != KeyPurpose::Estop || scope.sender.as_ref() != Some(by) {
            return Err(KeyError::Scope("not the sender's e-stop key"));
        }
        Ok(codec::decode_estop_signal(&body)?)
    }

    fn open_body(
        &mut self,
        keyexpr: &str,
        mut msg: Vec<u8>,
        kind: Kind,
    ) -> Result<(Bytes, Scope), KeyError> {
        let (opening, scope) = self.opening(&msg, kind)?;
        let scope = scope.clone();
        opening.finish(keyexpr, &mut msg)?;
        self.commit_open(opening.header())?;
        let end = msg.len() - TAG_LEN;
        Ok((Bytes::from(msg).slice(HEADER_LEN..end), scope))
    }
}

#[cfg(test)]
mod tests;
