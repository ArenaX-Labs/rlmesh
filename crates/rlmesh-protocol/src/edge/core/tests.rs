mod dispatch;
mod fence;
mod group;
mod rest;

use crate::authority::{Authority, AuthorityConfig};
use crate::wire::version::{PROTOCOL_MINOR, SPEC_VERSION};
use crate::wire::{
    AuthoritySnapshot, ClockMapping, Command, Fingerprint, InputRange, Lease, PriorityClass,
    ReasonCode, Request, Role, SessionId,
};

use super::*;

const GRACE: i64 = 100_000_000;
const MS: i64 = 1_000_000;

fn pid(id: &str) -> ParticipantId {
    ParticipantId::new(id).expect("id")
}

fn robot_map(hold_last: bool) -> String {
    let kind = if hold_last {
        r#""kind": "joints", "count": 6, "fields": ["pos"]"#
    } else {
        r#""kind": "x/joints", "fields": {"pos": ["float32", [6]]}"#
    };
    format!(
        r#"{{
            "cmd": {{{kind}, "hz": 1000,
                    "command": "position", "hold_max_ms": 10, "safe": "brake",
                    "max_action_age_ms": 200}},
            "grip": {{"kind": "gripper", "hz": 1000, "command": "position", "safe": "stop", "binary": true}},
            "arm": {{"kind": "joints", "hz": 1000, "count": 2, "fields": ["pos"],
                    "command": "position", "safe": "stop", "group": "arm", "limits": {{"pos": [-1, 1]}}}},
            "arm/tcp": {{"kind": "x/tcp", "hz": 1000, "fields": {{"dpos": ["float32", [3]]}},
                        "command": "delta", "safe": "stop", "group": "arm"}},
            "latched": {{"kind": "joints", "hz": 1000, "count": 6, "fields": ["pos"],
                        "command": "position", "hold_max_ms": 10, "safe": "brake",
                        "latch": true}},
            "short": {{"kind": "joints", "hz": 1000, "count": 6, "fields": ["pos"],
                      "command": "position", "safe": "stop", "max_action_age_ms": 40}},
            "tight": {{"kind": "joints", "hz": 1000, "count": 6, "fields": ["pos"],
                      "command": "position", "safe": "stop", "max_clock_error_ms": 5}},
            "mixed": {{"kind": "joints", "hz": 1000, "count": 6, "fields": ["pos"],
                      "command": "position", "safe": "stop", "group": "mixed"}},
            "mixed/strict": {{"kind": "joints", "hz": 1000, "count": 6, "fields": ["pos"],
                             "command": "position", "safe": "stop", "group": "mixed",
                             "max_clock_error_ms": 5}}
        }}"#
    )
}

struct Fixture {
    auth: Authority,
    edge: EdgeCore,
    snapshot: Option<AuthoritySnapshot>,
    observed: i64,
    mapping: Option<(i64, u64)>,
    tick_ns: Option<u64>,
}

impl Fixture {
    fn new() -> Self {
        Self::with(EdgeConfig::default(), true, &["cmd"], None)
    }

    fn with(config: EdgeConfig, hold_last: bool, paths: &[&str], tick_ns: Option<u64>) -> Self {
        let mut auth = Authority::new(
            SessionId::named("edge"),
            AuthorityConfig {
                lease_grace_ns: GRACE as u64,
                ..AuthorityConfig::default()
            },
        );
        for (id, roles, priority) in [
            ("robot", vec![Role::Embodiment], PriorityClass::Scripted),
            ("controller", vec![Role::Controller], PriorityClass::Model),
            ("operator", vec![Role::Controller], PriorityClass::Operator),
        ] {
            Self::run(
                &mut auth,
                id,
                Command::Attach {
                    name: id.into(),
                    roles,
                    priority,
                    protocol_minor: PROTOCOL_MINOR,
                    supports: Vec::new(),
                    requires: Vec::new(),
                    workflow_edition: String::new(),
                    estop: None,
                },
            );
        }
        Self::run(
            &mut auth,
            "robot",
            Command::DeclareParts {
                spec_version: SPEC_VERSION,
                robot_json: robot_map(hold_last),
                seal: Vec::new(),
            },
        );
        let channels: Vec<ChannelId> = auth
            .parts()
            .filter(|p| p.command.is_some())
            .map(|p| p.channel)
            .collect();
        for (id, fp) in [("controller", 1), ("operator", 2)] {
            Self::run(
                &mut auth,
                id,
                Command::DeclareBinding {
                    fingerprint: Fingerprint::from(fp),
                    revision: 1,
                    table_json: "{}".into(),
                    channels: channels.clone(),
                    replan_hz: 0.0,
                    contracts: Vec::new(),
                    grids: Vec::new(),
                },
            );
        }
        Self::run(&mut auth, "operator", Command::Arm);
        let parts = paths
            .iter()
            .map(|path| {
                auth.parts()
                    .find(|p| p.path.as_str() == *path)
                    .cloned()
                    .expect(path)
            })
            .collect();
        let edge = EdgeCore::new(parts, pid("robot"), config).expect("edge");
        Self {
            auth,
            edge,
            snapshot: None,
            observed: 0,
            mapping: Some((0, 0)),
            tick_ns,
        }
    }

    fn run(auth: &mut Authority, from: &str, command: Command) {
        let epoch = Some(auth.epoch());
        auth.apply(
            Request {
                from: pid(from),
                epoch,
                request_id: 0,
                command,
            },
            0,
        )
        .expect("apply");
    }

    fn ch(&self, path: &str) -> ChannelId {
        self.auth
            .parts()
            .find(|p| p.path.as_str() == path)
            .map(|p| p.channel)
            .expect(path)
    }

    fn grant_with(&mut self, from: &str, path: &str, release: &[&str], now: i64) -> Lease {
        let fingerprint = self.auth.binding(&pid(from)).expect("binding").fingerprint;
        let epoch = Some(self.auth.epoch());
        let command = Command::GrantLease {
            channels: vec![self.ch(path)],
            release: release.iter().map(|p| self.ch(p)).collect(),
            binding: fingerprint,
            ttl_ns: None,
        };
        self.auth
            .apply(
                Request {
                    from: pid(from),
                    epoch,
                    request_id: 0,
                    command,
                },
                now,
            )
            .expect("grant")
            .leases
            .remove(0)
    }

    fn grant(&mut self, from: &str, now: i64) -> Lease {
        self.grant_with(from, "cmd", &[], now)
    }

    fn publish(&mut self, now: i64) {
        let clocks = self
            .mapping
            .map(|(offset_ns, error_ns)| {
                ["robot", "controller", "operator"]
                    .into_iter()
                    .map(|id| ClockMapping {
                        participant: pid(id),
                        offset_ns,
                        error_ns,
                        rtt_ns: 0,
                        sample_ns: now,
                        drift_bound_ppm: 100.0,
                    })
                    .collect()
            })
            .unwrap_or_default();
        self.observed = now;
        let mut snapshot = self.auth.snapshot(clocks, now);
        if let Some(tick_ns) = self.tick_ns {
            snapshot.clock_mode = ClockMode::Virtual;
            snapshot.tick_ns = tick_ns;
        }
        self.snapshot = Some(snapshot);
    }

    #[allow(clippy::too_many_arguments)]
    fn chunk_for(
        &self,
        path: &str,
        source: &str,
        lease: &Lease,
        seq: u64,
        t0: i64,
        n: u32,
        fill: f32,
    ) -> ActionChunk {
        let part = self
            .auth
            .parts()
            .find(|p| p.path.as_str() == path)
            .expect(path);
        let command = part.command.as_ref().expect("commandable");
        let stride = command.layout().expect("layout").stride().expect("stride");
        let elements: usize = command
            .fields
            .iter()
            .map(|f| f.elements().unwrap_or(0) as usize)
            .sum();
        let mut action: Vec<u8> = core::iter::repeat_n(fill.to_le_bytes(), elements)
            .flatten()
            .collect();
        action.resize(stride, 0);
        ActionChunk {
            channel: part.channel,
            epoch: self.auth.epoch(),
            lease_token: lease.token,
            seq,
            source: pid(source),
            binding: lease.binding,
            based_on: vec![InputRange::one(ChannelId(99), seq)],
            t0_ns: t0,
            dt_ns: MS as u64,
            replace_from_ns: t0,
            valid_until_ns: t0 + 150 * MS,
            count: n,
            actions: Bytes::from(action.repeat(n as usize)),
            publish_ns: t0,
            tick: 0,
        }
    }

    fn chunk(&self, source: &str, lease: &Lease, seq: u64, t0: i64, n: u32) -> ActionChunk {
        self.chunk_for("cmd", source, lease, seq, t0, n, 0.0)
    }

    fn accept(&mut self, chunk: ActionChunk, at: i64) -> Result<SpliceOutcome, Rejection> {
        self.edge
            .accept(chunk, at, self.snapshot.as_ref(), self.observed)
    }

    fn tick(&mut self, at: i64) -> EdgeTick {
        self.edge.tick(at, self.snapshot.as_ref(), self.observed)
    }
}
