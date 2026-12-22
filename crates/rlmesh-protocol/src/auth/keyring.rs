//! The keys a process holds besides its pairwise ones, sans-IO: what the host delivered to
//! a participant, or what the host keeps to open its members' streams. One [`Keyring`]
//! per participant generation (inside its [`Link`](super::Link)), one in the host.
//!
//! - **Install.** A rotating key (a stream's) is installed only above every version seen
//!   for its slot and above the slot's retire floor; a fixed key (a lease's) by id. A
//!   same-id delivery with `send` switches a held key to sending without resetting its
//!   counters or windows. A participant never sends under a key whose sender is another
//!   participant or generation.
//! - **Retire.** `retire_through` drops a key and every older version of its slot, and
//!   raises the slot's floor so recovery never brings them back.
//! - **Rotation.** Every version above the floor is accepted until the first valid
//!   message under a newer one, which drops the older versions.
//! - **Discard.** A fixed key goes when its token, seen live in authority state, ends, or
//!   when the token hasn't appeared within [`UNSEEN_TTL_NS`] of installing it.
//!
//! Opening checks a message's kind against the key's purpose (its receiver's kinds), then
//! its body against the key's scope: a chunk's part, token and source, a sample's robot
//! and part.

use alloc::collections::{BTreeMap, BTreeSet};

use bytes::Bytes;

use crate::crypto::replay::Replayed;
use crate::crypto::sealed::{HEADER_LEN, Header, TAG_LEN};
use crate::crypto::{
    Body, Key, Kind, KindSet, OpenError, Opening, ReplayWindow, SealError, SealReceiver,
    SealSender, Sealing,
};
use crate::prelude::*;
use crate::segments::SegmentBuf;
use crate::wire::codec;
use crate::wire::error::WireError;
use crate::wire::{
    ActionChunk, AuthorityView, ChannelId, EstopSignal, IssuedKey, KeyDelivery, KeyPurpose,
    KeysAck, LeaseToken, LockstepRequest, LockstepResponse, ParticipantId, Sample, Security,
};

/// How long a fixed key waits for its token to appear in authority state before it is
/// discarded.
pub const UNSEEN_TTL_NS: i64 = 4_000_000_000;

/// The kinds a key of `purpose` carries.
pub fn kinds(purpose: KeyPurpose) -> KindSet {
    match purpose {
        KeyPurpose::Command => KindSet::of(&[Kind::ActionChunk, Kind::LockstepRequest]),
        KeyPurpose::LockstepReply => KindSet::of(&[Kind::LockstepReply]),
        KeyPurpose::Stream => KindSet::of(&[Kind::Sample, Kind::Applied]),
        KeyPurpose::Estop => KindSet::of(&[Kind::EstopSignal]),
    }
}

/// Everything about a held key but its bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scope {
    /// Its id.
    pub key_id: u32,
    /// What it is for.
    pub purpose: KeyPurpose,
    /// Who may send under it (`None`: the host).
    pub sender: Option<ParticipantId>,
    /// The robot it concerns.
    pub robot: Option<ParticipantId>,
    /// The parts it covers.
    pub channels: Vec<ChannelId>,
    /// A lease key's token.
    pub token: LeaseToken,
    /// A rotating key's version.
    pub version: u32,
    /// The level of its configured kinds.
    pub security: Security,
    /// The sender's generation.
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

/// One subscription's replay windows over a stream, by key and kind, and the newest key
/// version it accepted (the first valid message under a newer version restarts the stream's
/// sample high-water).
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

    /// Records a verified message under a key of `version`: whether it is the first under a
    /// newer version (the sender restarted, so its `seq`s did too).
    ///
    /// # Errors
    /// [`Replayed`]: a second copy verified meanwhile.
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

/// Why a key-scoped message was refused or not sealed.
#[derive(Debug, thiserror::Error)]
pub enum KeyError {
    /// Sealed under a key this process doesn't hold: drop it, and recover with `GetKeys` if the
    /// key should exist.
    #[error("key {0} is not held")]
    Unknown(u32),
    /// No held key may send this.
    #[error("no key to send {0}")]
    NoKey(&'static str),
    /// It opened, but its body is outside the key's scope.
    #[error("outside its key's scope: {0}")]
    Scope(&'static str),
    /// It failed to open.
    #[error(transparent)]
    Open(#[from] OpenError),
    /// It failed to seal.
    #[error(transparent)]
    Seal(#[from] SealError),
    /// It opened but did not decode.
    #[error(transparent)]
    Wire(#[from] WireError),
}

/// A process's delivered keys: see the module docs.
#[derive(Default)]
pub struct Keyring {
    me: Option<ParticipantId>,
    generation: u32,
    held: BTreeMap<u32, Box<Held>>,
    marks: BTreeMap<Slot, Mark>,
    // Fixed keys dropped: never installed again, so a late delivery or recovery reply cannot
    // restart their counters (a reused nonce) or replay windows.
    // TODO: grows by a few ids per lease for the life of a generation;
    // bound it if boards run sessions long enough to feel it.
    gone: BTreeSet<u32>,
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
    /// The keys of generation `generation` of `me` (`None`: the host, which only receives).
    pub fn new(me: Option<ParticipantId>, generation: u32) -> Self {
        Self {
            me,
            generation,
            ..Self::default()
        }
    }

    /// Applies a delivery at `now_ns` (this process's clock): what to acknowledge.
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

    /// Installs `key` (or switches a held one to sending): whether it now sends under it, or
    /// `None` when it is refused (another sender's key to send, a retired or superseded
    /// version).
    pub fn install(&mut self, key: &IssuedKey, now_ns: i64) -> Option<bool> {
        if key.send && (key.sender != self.me || key.generation != self.generation) {
            return None;
        }
        if !key.purpose.rotates() && self.gone.contains(&key.key_id) {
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

    /// Drops key `key_id` and, for a rotating key, every older version of its slot (which
    /// recovery never reinstalls).
    pub fn retire(&mut self, key_id: u32) {
        let Some(held) = self.held.remove(&key_id) else {
            return;
        };
        if !held.scope.purpose.rotates() {
            self.gone.insert(key_id);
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

    /// Takes an authority snapshot or a device view, if newer than the last: drops lease keys
    /// whose token ended (or never appeared within [`UNSEEN_TTL_NS`]), and every key once a
    /// newer generation of this participant took over.
    pub fn observe(&mut self, snapshot: &impl AuthorityView, now_ns: i64) {
        let order = (snapshot.revision(), snapshot.host_ns());
        if self.observed.is_some_and(|last| order <= last) {
            return;
        }
        self.observed = Some(order);
        if let Some(me) = &self.me
            && snapshot.generation(me).is_some_and(|g| g > self.generation)
        {
            let gone = &mut self.gone;
            gone.extend(
                self.held
                    .iter()
                    .filter(|(_, h)| !h.scope.purpose.rotates())
                    .map(|(id, _)| *id),
            );
            self.held.clear();
            return;
        }
        let leases = snapshot.leases();
        let gone = &mut self.gone;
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
                gone.insert(*id);
            }
            keep
        });
    }

    /// Whether key `key_id` is held.
    pub fn holds(&self, key_id: u32) -> bool {
        self.held.contains_key(&key_id)
    }

    /// The scopes of every held key, by id.
    pub fn scopes(&self) -> impl Iterator<Item = (&Scope, bool)> {
        self.held.values().map(|h| (&h.scope, h.tx.is_some()))
    }

    /// Whether this process may send `channel`'s samples (it holds that stream's key with
    /// `send`).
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
        self.opening_parsed(Header::parse(msg)?, kind)
    }

    fn opening_parsed(&self, header: Header, kind: Kind) -> Result<(Opening, &Scope), KeyError> {
        if header.kind != kind {
            return Err(OpenError::WrongKind(kind).into());
        }
        let held = self
            .held
            .get(&header.key_id)
            .ok_or(KeyError::Unknown(header.key_id))?;
        Ok((held.rx.begin_parsed(header)?, &held.scope))
    }

    /// Records the `seq` of a message an [`Opening`] verified.
    ///
    /// # Errors
    /// [`KeyError`]: a second copy, or a key retired meanwhile.
    pub fn commit_open(&mut self, header: &Header) -> Result<(), KeyError> {
        let id = header.key_id;
        self.held
            .get_mut(&id)
            .ok_or(KeyError::Unknown(id))?
            .rx
            .commit(header)?;
        self.opened(header)
    }

    /// A message under `header`'s key verified (its replay window kept elsewhere:
    /// [`StreamWindows`]): a rotating key's first drops its older versions.
    ///
    /// # Errors
    /// [`KeyError::Unknown`] for a key retired meanwhile.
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

    /// Takes the next `seq` for one of this robot's samples of `channel` (an `_applied` entry
    /// when `applied`), to seal without the caller's lock: the two-phase [`Self::seal_sample`].
    ///
    /// # Errors
    /// [`KeyError::NoKey`] before the stream's key reached this process.
    pub fn begin_sample(&mut self, channel: ChannelId, applied: bool) -> Result<Sealing, KeyError> {
        let me = self.me.clone();
        let kind = if applied { Kind::Applied } else { Kind::Sample };
        self.sender(kind, "this stream", |s| {
            s.purpose == KeyPurpose::Stream && s.robot == me && s.channels.contains(&channel)
        })
    }

    /// Checks a sample of `robot`'s stream `channel` against its stream key and replay window,
    /// to verify without the caller's lock (then [`Self::commit_open`]): the two-phase
    /// [`Self::open_sample`].
    ///
    /// # Errors
    /// [`KeyError`]: it is dropped.
    pub fn begin_open_sample(
        &self,
        msg: &[u8],
        robot: &ParticipantId,
        channel: ChannelId,
        applied: bool,
    ) -> Result<Opening, KeyError> {
        let kind = if applied { Kind::Applied } else { Kind::Sample };
        let (opening, scope) = self.opening(msg, kind)?;
        if scope.purpose != KeyPurpose::Stream
            || scope.robot.as_ref() != Some(robot)
            || !scope.channels.contains(&channel)
        {
            return Err(KeyError::Scope("not this stream's key"));
        }
        Ok(opening)
    }

    /// [`Self::begin_open_sample`] for one subscription, which keeps its own replay windows
    /// (`windows`): several subscriptions to one stream in one process each get every sample,
    /// and each refuses a repeat.
    ///
    /// # Errors
    /// [`KeyError`]: it is dropped.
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

    /// Seals `chunk` for `robot`'s edge on `keyexpr` (`c/{robot}/{path}`), under the `k_cmd` of
    /// its token for its part.
    ///
    /// # Errors
    /// [`KeyError::NoKey`] without that key.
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

    /// Opens a chunk to this robot received on `keyexpr`: under a `k_cmd` for this robot whose
    /// part, token and sender match the chunk's.
    ///
    /// # Errors
    /// [`KeyError`]: it is dropped.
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

    /// Seals one of this robot's samples on `keyexpr` (`d/{robot}/{path}`, `_applied` for an
    /// applied entry) under its stream's newest sending key.
    ///
    /// # Errors
    /// [`KeyError::NoKey`] before the stream's key reached this process.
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

    /// Opens a sample of `robot` received on `keyexpr`, an applied entry when `applied`: under
    /// a stream key of that robot covering its part.
    ///
    /// # Errors
    /// [`KeyError`]: it is dropped.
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

    /// Seals a lockstep request to `robot` under token `token`'s `k_cmd` for that robot (the
    /// one with the lowest id).
    ///
    /// # Errors
    /// [`KeyError::NoKey`] without a lease key.
    pub fn seal_lockstep_request(
        &mut self,
        keyexpr: &str,
        robot: &ParticipantId,
        token: LeaseToken,
        request: &LockstepRequest,
    ) -> Result<Vec<u8>, KeyError> {
        let body = codec::encode_lockstep_request(request);
        self.seal(Kind::LockstepRequest, keyexpr, &body, "lockstep", |s| {
            s.purpose == KeyPurpose::Command && s.robot.as_ref() == Some(robot) && s.token == token
        })
    }

    /// Opens a lockstep request to this robot: the request and the token of the key it came
    /// under, which the robot checks against its view.
    ///
    /// # Errors
    /// [`KeyError`]: it is dropped.
    pub fn open_lockstep_request(
        &mut self,
        keyexpr: &str,
        msg: Vec<u8>,
    ) -> Result<(LockstepRequest, LeaseToken), KeyError> {
        let me = self.me.clone();
        let (body, scope) = self.open_body(keyexpr, msg, Kind::LockstepRequest)?;
        if scope.purpose != KeyPurpose::Command || scope.robot != me {
            return Err(KeyError::Scope("not a command key for this robot"));
        }
        let token = scope.token;
        Ok((codec::decode_lockstep_request(body)?, token))
    }

    /// Seals this robot's lockstep response under token `token`'s `k_obs`.
    ///
    /// # Errors
    /// [`KeyError::NoKey`] without it.
    pub fn seal_lockstep_response(
        &mut self,
        keyexpr: &str,
        token: LeaseToken,
        response: &LockstepResponse,
    ) -> Result<Vec<u8>, KeyError> {
        Ok(self
            .seal_lockstep_response_segments(keyexpr, token, response)?
            .concat())
    }

    /// [`seal_lockstep_response`](Self::seal_lockstep_response), the message in the buffers
    /// it lies in: an integrity-only response shares its large slabs instead of copying them.
    ///
    /// # Errors
    /// [`KeyError::NoKey`] without the lease's `k_obs`.
    pub fn seal_lockstep_response_segments(
        &mut self,
        keyexpr: &str,
        token: LeaseToken,
        response: &LockstepResponse,
    ) -> Result<Vec<Bytes>, KeyError> {
        let me = self.me.clone();
        let sealing = self.sender(Kind::LockstepReply, "lockstep", |s| {
            s.purpose == KeyPurpose::LockstepReply && s.robot == me && s.token == token
        })?;
        Ok(sealing.finish_segments(keyexpr, |out| {
            codec::encode_lockstep_response_into(response, out);
        })?)
    }

    /// Opens `robot`'s lockstep response under token `token`'s `k_obs`.
    ///
    /// # Errors
    /// [`KeyError`]: it is dropped.
    pub fn open_lockstep_response(
        &mut self,
        keyexpr: &str,
        msg: Vec<u8>,
        robot: &ParticipantId,
        token: LeaseToken,
    ) -> Result<LockstepResponse, KeyError> {
        let (body, scope) = self.open_body(keyexpr, msg, Kind::LockstepReply)?;
        if scope.purpose != KeyPurpose::LockstepReply
            || scope.robot.as_ref() != Some(robot)
            || scope.token != token
        {
            return Err(KeyError::Scope("not this lease's reply key"));
        }
        Ok(codec::decode_lockstep_response(body)?)
    }

    /// [`open_lockstep_response`](Self::open_lockstep_response) for a message held in the
    /// buffers it arrived in: an integrity-only one is verified there, and each large slab is
    /// copied once, into an aligned buffer of its own.
    ///
    /// # Errors
    /// [`KeyError`]: it is dropped.
    pub fn open_lockstep_response_segments(
        &mut self,
        keyexpr: &str,
        msg: &[&[u8]],
        robot: &ParticipantId,
        token: LeaseToken,
    ) -> Result<LockstepResponse, KeyError> {
        let msg = SegmentBuf::new(msg);
        let (opening, scope) =
            self.opening_parsed(Header::parse_segments(&msg)?, Kind::LockstepReply)?;
        let scope = scope.clone();
        let body = opening.finish_segments(keyexpr, &msg)?;
        self.commit_open(opening.header())?;
        if scope.purpose != KeyPurpose::LockstepReply
            || scope.robot.as_ref() != Some(robot)
            || scope.token != token
        {
            return Err(KeyError::Scope("not this lease's reply key"));
        }
        Ok(match body {
            Body::Clear(body) => codec::decode_lockstep_response(body)?,
            Body::Decrypted(body) => codec::decode_lockstep_response(body)?,
        })
    }

    /// Seals this participant's e-stop signal.
    ///
    /// # Errors
    /// [`KeyError::NoKey`] without its key: this generation isn't attached.
    pub fn seal_estop(&mut self, keyexpr: &str, signal: &EstopSignal) -> Result<Vec<u8>, KeyError> {
        let (me, generation) = (self.me.clone(), self.generation);
        let body = codec::encode_estop_signal(signal);
        self.seal(Kind::EstopSignal, keyexpr, &body, "an e-stop signal", |s| {
            s.purpose == KeyPurpose::Estop && s.sender == me && s.generation == generation
        })
    }

    /// Opens `by`'s e-stop signal received on `keyexpr`: under the `k_estop` of `by`'s current
    /// generation, and no one else's.
    ///
    /// # Errors
    /// [`KeyError`]: it is dropped (a non-member, a forgery, an ended
    /// generation, or a key this edge doesn't hold yet).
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

    /// Opens `msg` (which must be `kind`) and returns its body, sliced from the buffer without
    /// a copy, and its key's scope.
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
