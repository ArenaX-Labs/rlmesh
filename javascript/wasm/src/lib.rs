//! The browser's session core: `rlmesh_protocol` behind wasm-bindgen, one instance per Worker of the
//! `rlmesh` npm package. [`ControlSession`] is this participant's view of the authority, its clock and
//! its leases; [`Streams`] decodes samples and applies the session's receive rules.
//!
//! Times cross as `f64` ms since the UNIX epoch and are `i64` ns inside. Malformed input is a
//! `JsError`, never a panic, which would end the instance.

pub mod decl;
pub mod frame;

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use bytes::Bytes;
use js_sys::{Array, Float64Array, Object, Uint8Array};
use rlmesh_protocol::clock::{OffsetEstimate, OffsetEstimator, OffsetEstimatorConfig};
use rlmesh_protocol::lease::{LeaseChange, LeaseClient};
use rlmesh_protocol::stream::{SampleStats, check_sample};
use rlmesh_protocol::wire::codec;
use rlmesh_protocol::wire::{
    AuthoritySnapshot, ChannelId, Command, CtlReply, Epoch, Fingerprint, Health, Heartbeat, Lease,
    LeaseToken, Mode, ParticipantId, ReasonCode, Request, StreamSpec, TimingSample,
};
use wasm_bindgen::prelude::*;

use crate::decl::set;

/// Logs a panic's message, which the trap JS sees does not carry.
#[wasm_bindgen(start)]
pub fn start() {
    console_error_panic_hook::set_once();
}

fn ms_to_ns(ms: f64) -> i64 {
    (ms * 1e6) as i64
}

fn ns_to_ms(ns: i64) -> f64 {
    ns as f64 / 1e6
}

fn err(message: impl std::fmt::Display) -> JsError {
    JsError::new(&message.to_string())
}

/// Goes on with a lease the host issued again under a new token, as it does when what the page may
/// command changes with the robots in the session. Returns whether `client` holds it.
fn adopt(
    client: &mut LeaseClient,
    me: Option<&ParticipantId>,
    snapshot: &AuthoritySnapshot,
    clock: Option<&OffsetEstimate>,
    now_ns: i64,
) -> bool {
    let Some(lease) = snapshot
        .lease(client.channel())
        .filter(|lease| Some(&lease.holder) == me)
    else {
        return false;
    };
    // Dated a whole ttl ago, so that only the host's own expiry sets the deadline.
    let ttl_ns = i64::try_from(lease.ttl_ns).unwrap_or(i64::MAX);
    let _ = client.request(lease.binding, None, now_ns.saturating_sub(ttl_ns));
    let reply = CtlReply {
        request_id: 0,
        result: Ok(()),
        state: snapshot.clone(),
        leases: vec![lease.clone()],
        keys: Vec::new(),
    };
    client.on_reply(&reply, clock, now_ns)
}

struct Stream {
    path: String,
    spec: StreamSpec,
    stats: SampleStats,
}

/// The samples of one data Worker.
#[wasm_bindgen]
#[derive(Default)]
pub struct Streams {
    state: Option<AuthoritySnapshot>,
    /// Session time minus this machine's, by the host's mapping of this participant.
    offset_ns: Option<i64>,
    streams: Vec<Stream>,
}

#[wasm_bindgen]
impl Streams {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Streams {
        Streams::default()
    }

    /// Takes the host's snapshot. Returns the streams whose part was declared again, which start over
    /// and need a new subscription.
    pub fn set_state(&mut self, bytes: &[u8]) -> Result<Vec<String>, JsError> {
        let snapshot = codec::decode_state(bytes).map_err(err)?;
        if self
            .state
            .as_ref()
            .is_some_and(|old| !snapshot.is_newer_than(old))
        {
            return Ok(Vec::new());
        }
        let mut again = Vec::new();
        for stream in &mut self.streams {
            if let Some(spec) = decl::stream(&snapshot, &stream.path)
                && spec.channel != stream.spec.channel
            {
                stream.spec = spec;
                stream.stats = SampleStats::default();
                again.push(stream.path.clone());
            }
        }
        self.state = Some(snapshot);
        Ok(again)
    }

    pub fn set_clock(&mut self, offset_ms: f64) {
        self.offset_ns = offset_ms.is_finite().then(|| ms_to_ns(offset_ms));
    }

    /// Adds the stream at `path`; its place in the order added is its subscription id.
    pub fn add_stream(&mut self, path: &str) -> Result<(), JsError> {
        let spec = self
            .state
            .as_ref()
            .and_then(|s| decl::stream(s, path))
            .ok_or_else(|| err(format!("{path} is not a declared stream")))?;
        self.streams.push(Stream {
            path: path.to_string(),
            spec,
            stats: SampleStats::default(),
        });
        Ok(())
    }

    /// The sample in a `SAMPLE` frame, or `undefined` when the receive rules refuse it.
    pub fn decode(&mut self, bytes: Vec<u8>, now_ms: f64) -> Result<JsValue, JsError> {
        if bytes.first() != Some(&frame::SAMPLE) || bytes.len() < frame::SAMPLE_HEADER {
            return Err(err("not a sample frame"));
        }
        let id = frame::read_id(&bytes).ok_or_else(|| err("short frame"))?;
        let Some(stream) = self.streams.get_mut(id as usize) else {
            return Ok(JsValue::UNDEFINED);
        };
        let sample =
            codec::decode_sample(Bytes::from(bytes).slice(frame::SAMPLE_HEADER..)).map_err(err)?;
        let epoch = self.state.as_ref().map_or(Epoch(0), |s| s.epoch);
        if check_sample(&stream.spec, &sample).is_err()
            || !stream.stats.accept(sample.seq, sample.epoch, epoch, false)
        {
            return Ok(JsValue::UNDEFINED);
        }
        let theirs = self
            .state
            .as_ref()
            .and_then(|s| s.clock(&stream.spec.owner));
        let shift = match (theirs, self.offset_ns) {
            (Some(theirs), Some(mine)) => theirs.offset_ns.saturating_sub(mine),
            _ => 0,
        };
        let captured = ns_to_ms(sample.capture_ns.saturating_add(shift));
        let format = decl::format_of(&stream.spec);
        let o = Object::new();
        set(&o, "id", id);
        set(&o, "seq", sample.seq as f64);
        set(&o, "capturedAt", captured);
        set(&o, "ageMs", now_ms - captured);
        set(&o, "format", format);
        if format == "numbers" {
            let mut values = Vec::new();
            decl::unpack_f64(
                &stream.spec.fields,
                &stream.spec.layout,
                &sample.payload,
                &mut values,
            );
            set(&o, "data", Float64Array::from(&values[..]));
        } else {
            set(&o, "data", Uint8Array::from(&sample.payload[..]));
        }
        if format == "text" {
            set(
                &o,
                "text",
                std::str::from_utf8(&sample.payload).map_err(err)?,
            );
        }
        if let [field] = stream.spec.fields.as_slice()
            && let Some((height, width)) = field.rgb8_dims()
        {
            set(&o, "width", width);
            set(&o, "height", height);
        }
        if let Some(applied) = sample.applied {
            set(&o, "mode", decl::edge_mode_name(applied.mode));
        }
        Ok(o.into())
    }
}

const SENT: usize = 64;

/// This participant: its clock, its leases and what it asks of the host.
#[wasm_bindgen]
pub struct ControlSession {
    me: Option<ParticipantId>,
    state: Option<AuthoritySnapshot>,
    estimator: OffsetEstimator,
    offset_ns: i64,
    beats: u64,
    sent: VecDeque<(u64, i64)>,
    completed: Option<TimingSample>,
    leases: BTreeMap<String, LeaseClient>,
    grants: BTreeMap<u32, (String, Fingerprint)>,
    requests: u32,
    returned: BTreeSet<LeaseToken>,
}

impl ControlSession {
    fn me(&self) -> Result<&ParticipantId, JsError> {
        self.me.as_ref().ok_or_else(|| err("not connected"))
    }

    fn state(&self) -> Result<&AuthoritySnapshot, JsError> {
        self.state.as_ref().ok_or_else(|| err("not connected"))
    }

    fn estimate(&self, now_ns: i64) -> Option<OffsetEstimate> {
        self.estimator
            .estimate(now_ns.saturating_add(self.offset_ns))
    }

    fn request(&mut self, command: Command) -> Result<(u32, Vec<u8>), JsError> {
        self.requests = self.requests.wrapping_add(1);
        let body = codec::encode_request(&Request {
            from: self.me()?.clone(),
            epoch: self.state.as_ref().map(|s| s.epoch),
            request_id: u64::from(self.requests),
            command,
        });
        let frame = frame::with_id(frame::REQUEST, self.requests, &body);
        Ok((self.requests, frame))
    }

    /// Takes a snapshot: the leases it ends, and what it shows when something changed.
    fn take_state(&mut self, snapshot: AuthoritySnapshot, now_ns: i64, event: &Object) {
        if self
            .state
            .as_ref()
            .is_some_and(|old| !snapshot.is_newer_than(old))
        {
            return;
        }
        let clock = self.estimate(now_ns);
        let revoked = Array::new();
        for (path, client) in &mut self.leases {
            if let Some(LeaseChange::Revoked(reason)) =
                client.on_snapshot(&snapshot, clock.as_ref(), now_ns)
                && !adopt(client, self.me.as_ref(), &snapshot, clock.as_ref(), now_ns)
            {
                let o = Object::new();
                set(&o, "path", path.as_str());
                set(&o, "reason", reason);
                revoked.push(&o);
            }
        }
        set(event, "revoked", revoked);
        if self
            .state
            .as_ref()
            .is_none_or(|old| old.revision != snapshot.revision)
        {
            let mine = self.me.as_ref().and_then(|me| snapshot.binding(me));
            set(event, "changed", true);
            set(event, "mode", decl::mode_name(snapshot.mode));
            set(
                event,
                "modeReason",
                snapshot.mode_reason.code.name().to_ascii_lowercase(),
            );
            set(
                event,
                "bound",
                mine.is_some() || snapshot.parts.iter().all(|p| p.command.is_none()),
            );
            set(event, "parts", decl::parts(&snapshot));
        }
        self.state = Some(snapshot);
    }
}

#[wasm_bindgen]
impl ControlSession {
    #[wasm_bindgen(constructor)]
    #[allow(clippy::new_without_default)]
    pub fn new() -> ControlSession {
        ControlSession {
            me: None,
            state: None,
            estimator: OffsetEstimator::new(OffsetEstimatorConfig::default()),
            offset_ns: 0,
            beats: 0,
            sent: VecDeque::with_capacity(SENT),
            completed: None,
            leases: BTreeMap::new(),
            grants: BTreeMap::new(),
            requests: 0,
            returned: BTreeSet::new(),
        }
    }

    pub fn set_participant(&mut self, id: &str) -> Result<(), JsError> {
        self.me = Some(ParticipantId::new(id).map_err(err)?);
        Ok(())
    }

    /// Takes one frame of the control socket. Returns `{type, request?, error?, code?, revoked?,
    /// changed?, again?, ...}`: the request it answers, the leases it ended, the session when it
    /// changed, and a part to ask for again.
    pub fn on_frame(&mut self, bytes: Vec<u8>, now_ms: f64) -> Result<JsValue, JsError> {
        let now_ns = ms_to_ns(now_ms);
        let event = Object::new();
        match bytes.first() {
            Some(&frame::STATE) => {
                set(&event, "type", "state");
                let snapshot = codec::decode_state(&bytes[1..]).map_err(err)?;
                self.take_state(snapshot, now_ns, &event);
            }
            Some(&frame::ECHO) => {
                let echo = codec::decode_echo(&bytes[1..]).map_err(err)?;
                // The gateway's participant may have sent heartbeats of its own.
                if self.sent.contains(&(echo.seq, echo.t1_ns)) {
                    let sample = echo.complete(now_ns);
                    if self.estimator.add(sample) {
                        if let Some(e) = self.estimator.estimate(echo.t3_ns) {
                            self.offset_ns = e.offset_ns;
                        }
                        self.completed = Some(sample);
                    }
                }
            }
            Some(&frame::REPLY) => {
                let id = frame::read_id(&bytes).ok_or_else(|| err("short reply"))?;
                let reply: CtlReply = codec::decode_reply(&bytes[5..]).map_err(err)?;
                let clock = self.estimate(now_ns);
                set(&event, "request", id);
                if let Some((path, asked)) = self.grants.remove(&id)
                    && let Some(client) = self.leases.get_mut(&path)
                    && !client.on_reply(&reply, clock.as_ref(), now_ns)
                {
                    // Refused under a binding that changed while the request was on its way.
                    let now = self.me.as_ref().and_then(|me| reply.state.binding(me));
                    if now.is_some_and(|b| b.fingerprint != asked) {
                        set(&event, "again", path.as_str());
                    }
                    set(&event, "error", format!("{path} was not granted in time"));
                    self.leases.remove(&path);
                }
                if let Err(e) = &reply.result {
                    set(&event, "error", e.message.as_str());
                    set(&event, "code", format!("{:?}", e.status));
                }
                self.take_state(reply.state, now_ns, &event);
            }
            _ => return Err(err("not a control frame")),
        }
        Ok(event.into())
    }

    pub fn heartbeat(&mut self, now_ms: f64) -> Result<Vec<u8>, JsError> {
        self.beats += 1;
        let t1_ns = ms_to_ns(now_ms);
        if self.sent.len() == SENT {
            self.sent.pop_front();
        }
        self.sent.push_back((self.beats, t1_ns));
        let (epoch, mode) = self
            .state
            .as_ref()
            .map_or((Epoch(0), Mode::Disarmed), |s| (s.epoch, s.mode));
        let heartbeat = codec::encode_heartbeat(&Heartbeat {
            participant: self.me()?.clone(),
            epoch,
            mode,
            seq: self.beats,
            t1_ns,
            previous: self.completed.take(),
            last_seq_seen: Vec::new(),
            last_chunk_accepted: 0,
            last_chunk_applied: 0,
            queue_depth: 0,
            health: Health::Ok,
            rejected: Vec::new(),
            clock_refused: Vec::new(),
            chunk_timing: Vec::new(),
            chunks_accepted: 0,
            datagram: None,
        });
        Ok(frame::tagged(frame::HEARTBEAT, &heartbeat))
    }

    /// Session time minus this machine's, in ms (`NaN` before an estimate).
    pub fn offset_ms(&self, now_ms: f64) -> f64 {
        self.estimate(ms_to_ns(now_ms))
            .map_or(f64::NAN, |e| ns_to_ms(e.offset_ns))
    }

    /// The request frame that asks for the lease on `path`.
    pub fn request_lease(&mut self, path: &str, now_ms: f64) -> Result<Vec<u8>, JsError> {
        let state = self.state()?;
        let me = self.me()?.clone();
        let channel = decl::control(state, path)
            .ok_or_else(|| err(format!("{path} takes no commands")))?
            .channel;
        let binding = state
            .binding(&me)
            .filter(|b| b.channels.contains(&channel))
            .map(|b| b.fingerprint)
            .ok_or_else(|| err(format!("this connection may not command {path}")))?;
        let mut client = LeaseClient::new(me, channel, 100_000_000);
        let command = client.request(binding, None, ms_to_ns(now_ms));
        let (id, frame) = self.request(command)?;
        self.leases.insert(path.to_string(), client);
        self.grants.insert(id, (path.to_string(), binding));
        Ok(frame)
    }

    /// Gives `path` back: the request frame, when it was held.
    pub fn release(&mut self, path: &str) -> Result<Option<Vec<u8>>, JsError> {
        let command = self.leases.remove(path).and_then(|mut c| c.release());
        command
            .map(|command| self.request(command).map(|(_, frame)| frame))
            .transpose()
    }

    /// Drops `path`'s lease without a word to the host: the connection that held it is gone.
    pub fn forget(&mut self, path: &str) {
        self.leases.remove(path);
    }

    pub fn lease_paths(&self) -> Vec<String> {
        self.leases.keys().cloned().collect()
    }

    /// The request frames that give back what the host grants this participant and nothing here holds:
    /// a grant that came too late.
    pub fn orphans(&mut self, now_ms: f64) -> Result<Vec<Uint8Array>, JsError> {
        let (Some(me), Some(state)) = (&self.me, &self.state) else {
            return Ok(Vec::new());
        };
        let clients = &mut self.leases;
        let mut wanted = |lease: &&Lease| {
            clients
                .values_mut()
                .filter(|c| c.channel() == lease.channel)
                .any(|c| {
                    c.token() == lease.token || c.state(ms_to_ns(now_ms)).name() == "requested"
                })
        };
        let orphans: Vec<(ChannelId, LeaseToken)> = state
            .leases
            .iter()
            .filter(|lease| &lease.holder == me && !self.returned.contains(&lease.token))
            .filter(|lease| !wanted(lease))
            .map(|lease| (lease.channel, lease.token))
            .collect();
        let give_back = |(channel, token)| {
            self.returned.insert(token);
            let command = Command::ReleaseLease {
                channels: vec![channel],
                token,
                to: None,
            };
            self.request(command)
                .map(|(_, frame)| Uint8Array::from(&frame[..]))
        };
        orphans.into_iter().map(give_back).collect()
    }

    /// The leases that lapsed on this side, though the host may still list them.
    pub fn expired(&mut self, now_ms: f64) -> Vec<String> {
        let now_ns = ms_to_ns(now_ms);
        let lapsed = |c: &mut LeaseClient| c.state(now_ns).name() == "expired";
        self.leases
            .iter_mut()
            .filter_map(|(path, c)| lapsed(c).then(|| path.clone()))
            .collect()
    }

    pub fn holds(&mut self, path: &str, now_ms: f64) -> bool {
        self.leases
            .get_mut(path)
            .is_some_and(|c| matches!(c.state(ms_to_ns(now_ms)).name(), "held" | "expiring"))
    }

    /// The request frame of `arm`, `disarm`, `rearm` (the robot `arg`) or `estop` (because `arg`).
    pub fn verb(&mut self, verb: &str, arg: &str) -> Result<Vec<u8>, JsError> {
        let command = match verb {
            "arm" => Command::Arm,
            "disarm" => Command::Disarm,
            "rearm" => Command::Rearm {
                robot: ParticipantId::new(arg).map_err(err)?,
            },
            "estop" => Command::Estop {
                reason: arg.to_string(),
                code: ReasonCode::EstopRemote,
                origin: None,
                at_ns: 0,
            },
            other => return Err(err(format!("no verb {other}"))),
        };
        self.request(command).map(|(_, frame)| frame)
    }

    /// A command for `path`: `values` twice, `period_ms` apart from now, void after both, so one
    /// late command does not starve the robot.
    pub fn command(
        &mut self,
        path: &str,
        values: &[f64],
        period_ms: f64,
        now_ms: f64,
    ) -> Result<Vec<u8>, JsError> {
        let now_ns = ms_to_ns(now_ms);
        let offset = self
            .estimate(now_ns)
            .ok_or_else(|| err("no clock yet"))?
            .offset_ns;
        let command = decl::control(self.state()?, path)
            .and_then(|p| p.command.as_ref())
            .ok_or_else(|| err(format!("{path} takes no commands")))?;
        let actions = decl::pack_command(command, values).map_err(err)?.repeat(2);
        let period_ns = ms_to_ns(period_ms.max(0.1));
        let t0_ns = now_ns.saturating_add(offset);
        let void_ns = t0_ns.saturating_add(period_ns.saturating_mul(2));
        let client = self
            .leases
            .get_mut(path)
            .ok_or_else(|| err(format!("no lease on {path}")))?;
        let chunk = client
            .chunk(
                Bytes::from(actions),
                2,
                t0_ns,
                period_ns.unsigned_abs(),
                void_ns,
                Vec::new(),
                now_ns,
            )
            .map_err(err)?;
        let mut out = vec![frame::CHUNK];
        for segment in &codec::encode_chunk(&chunk).map_err(err)?.segments {
            out.extend_from_slice(segment);
        }
        Ok(out)
    }
}
