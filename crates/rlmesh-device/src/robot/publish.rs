use alloc::string::String;
use alloc::vec::Vec;

use bytes::Bytes;
use rlmesh_protocol::datagram::Kind as DatagramKind;
use rlmesh_protocol::edge::Rejection;
use rlmesh_protocol::wire::{
    ChannelId, ClockMode, Command, Epoch, Mode, ParticipantId, Plan, Sample, SessionKeys,
    StreamSpec,
};

use super::datagram::DatagramLink;
use super::{Action, CLASS_CONTROL, Robot, class_of, ns};

/// Why [`Robot::publish`] sent nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PublishError {
    NotReady,
    UnknownPart,
    Invalid,
    NoMemory,
}

/// Whole microseconds: a classic ESP32 has no double-precision unit, and this
/// runs on every sample.
#[derive(Debug)]
struct Gate {
    period_us: u64,
    credit_us: u64,
    last_us: Option<u64>,
}

impl Gate {
    const BURST: u64 = 2;

    fn new(hz: f64) -> Self {
        let period_us = ((1e6 / hz) as u64).max(1);
        Self {
            period_us,
            credit_us: period_us.saturating_mul(Self::BURST),
            last_us: None,
        }
    }

    fn admit(&mut self, now_us: u64) -> bool {
        if let Some(last) = self.last_us {
            let earned = self.credit_us.saturating_add(now_us.saturating_sub(last));
            self.credit_us = earned.min(self.period_us.saturating_mul(Self::BURST));
        }
        self.last_us = Some(now_us);
        let admitted = self.credit_us >= self.period_us;
        if admitted {
            self.credit_us -= self.period_us;
        }
        admitted
    }
}

/// What a stream nobody demands (no delivery plan, no `send` ceiling) is published at, in
/// hertz.
pub const UNDEMANDED_HZ: f64 = 10.0;

#[derive(Debug, Default)]
pub(super) struct Outlet {
    seq: u64,
    revision: u64,
    plan: Option<Plan>,
    gate: Option<Gate>,
}

impl Outlet {
    fn install(&mut self, revision: u64, plan: Option<Plan>, ceiling: Option<f64>, fixed: bool) {
        let rate = match plan {
            _ if fixed => None,
            Some(Plan::Latest { hz }) => Some(ceiling.filter(|c| *c < hz).unwrap_or(hz)),
            Some(Plan::Every) => ceiling,
            None => Some(ceiling.unwrap_or(UNDEMANDED_HZ)),
        };
        if self.revision == revision && self.plan == plan && self.gate.is_some() == rate.is_some() {
            return;
        }
        self.revision = revision;
        self.plan = plan;
        self.gate = rate.map(Gate::new);
    }

    pub(super) fn admit(&mut self, now_us: u64) -> bool {
        self.gate.as_mut().is_none_or(|g| g.admit(now_us))
    }

    pub(super) fn next_seq(&mut self) -> u64 {
        self.seq += 1;
        self.seq
    }
}

pub(super) struct Published {
    pub(super) spec: StreamSpec,
    pub(super) key: String,
    class: u8,
}

impl Published {
    pub(super) fn new(keys: &SessionKeys, me: &ParticipantId, spec: StreamSpec) -> Self {
        Self {
            key: keys.data(me, &spec.path),
            class: class_of(spec.priority),
            spec,
        }
    }
}

/// One stream's samples over every attach.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Streamed {
    /// Offered: published by the sketch, or applied by an edge.
    pub offered: u64,
    /// Sent: the rest its delivery plan coalesced, or the heap had no room for.
    pub sent: u64,
}

/// One part's streams as they are published: what each offered and sent, and the rate its
/// delivery plan allows now.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct Publishing {
    pub state: Streamed,
    /// The rate the state's plan allows, in hertz: `None` for every sample.
    pub state_hz: Option<f64>,
    pub applied: Streamed,
    pub applied_hz: Option<f64>,
}

fn refill<T, I: Iterator<Item = T>>(v: &mut Vec<T>, items: impl Fn() -> I) -> bool {
    v.clear();
    if v.try_reserve(items().count()).is_err() {
        return false;
    }
    v.extend(items());
    true
}

pub(super) fn send(
    datagram: &mut Option<DatagramLink>,
    route: Option<u16>,
    stream: &Published,
    payload: Vec<u8>,
) -> Action {
    let framed = route.and_then(|route| {
        datagram
            .as_mut()?
            .frame(DatagramKind::Sample, route, &payload)
    });
    match framed {
        Some(framed) => Action::Datagram {
            lane: stream.key.clone(),
            payload: framed,
        },
        None => Action::Publish {
            class: stream.class,
            key: stream.key.clone(),
            payload,
        },
    }
}

impl Robot {
    /// Heartbeats and samples it skipped sending because the heap had no room for them
    /// ([`crate::heap`]), over every attach.
    pub fn unsent(&self) -> u64 {
        self.unsent
    }

    /// Part `part`'s streams as they are published: counted over every attach, with the rates
    /// the plans allow now (`None` for a part this map doesn't have).
    pub fn publishing(&self, part: usize) -> Option<Publishing> {
        let [state, applied] = *self.streamed.get(part)?;
        let rate = |channel: Option<ChannelId>| {
            let gate = self.seqs.get(&channel?)?.gate.as_ref()?;
            Some(1e6 / gate.period_us as f64)
        };
        let spec = self.parts.get(part);
        Some(Publishing {
            state,
            state_hz: rate(spec.map(|p| p.channel)),
            applied,
            applied_hz: rate(spec.and_then(|p| p.applied_channel)),
        })
    }

    /// Publishes a sample of part `part`: `value` in its packed layout, with or without the
    /// padding after its last field, captured at `capture_us` (this board's clock).
    ///
    /// # Errors
    /// [`PublishError`]: nothing was sent.
    pub fn publish(
        &mut self,
        part: usize,
        capture_us: u64,
        value: &[u8],
        now_us: u64,
    ) -> Result<(), PublishError> {
        if part >= self.paths.len() {
            return Err(PublishError::UnknownPart);
        }
        let (Some(stream), Some(link)) = (self.samples.get(part), self.link.as_mut()) else {
            return Err(PublishError::NotReady);
        };
        let stream = stream.as_ref().ok_or(PublishError::Invalid)?;
        let value = stream.spec.layout.pad(value);
        stream
            .spec
            .check_payload(&value)
            .map_err(|_| PublishError::Invalid)?;
        if let Some(counted) = self.streamed.get_mut(part) {
            counted[0].offered += 1;
        }
        let outlet = self.seqs.entry(stream.spec.channel).or_default();
        if !outlet.admit(now_us) {
            return Ok(());
        }
        if !crate::heap::room() {
            self.unsent = self.unsent.saturating_add(1);
            return Err(PublishError::NoMemory);
        }
        let sample = Sample {
            channel: stream.spec.channel,
            epoch: self.view.as_ref().map_or(Epoch(0), |s| s.epoch),
            seq: outlet.next_seq(),
            capture_ns: ns(capture_us),
            publish_ns: ns(now_us),
            tick: 0,
            payload: Bytes::from(value.into_owned()),
            applied: None,
        };
        match link.seal_sample(&stream.key, &sample, false) {
            Ok(payload) => {
                let route = self
                    .datagram
                    .as_ref()
                    .and_then(|d| d.up_route(stream.spec.channel));
                self.out
                    .push(send(&mut self.datagram, route, stream, payload));
                if let Some(counted) = self.streamed.get_mut(part) {
                    counted[0].sent += 1;
                }
                Ok(())
            }
            Err(err) => {
                self.missing_key(&err, now_us);
                Err(PublishError::NotReady)
            }
        }
    }

    pub(super) fn sync_demands(&mut self) {
        let Some(view) = self.view.as_ref() else {
            return;
        };
        let wall = view.clock_mode == ClockMode::Wall;
        let mut acks = Vec::new();
        for part in &self.parts {
            let streams = [
                (Some(part.channel), part.send_policy().hz, part.event),
                (part.applied_channel, None, false),
            ];
            for (channel, ceiling, event) in streams {
                let Some(channel) = channel else {
                    continue;
                };
                let demand = view.demands.iter().find(|d| d.channel == channel);
                let fixed = event || !wall;
                self.seqs.entry(channel).or_default().install(
                    demand.map_or(0, |d| d.revision),
                    demand.map(|d| d.plan),
                    ceiling.filter(|_| !fixed),
                    fixed,
                );
                let Some(demand) = demand.filter(|d| d.acked < d.revision) else {
                    continue;
                };
                let ack = Command::DemandAck {
                    channel,
                    revision: demand.revision,
                };
                acks.push(ack);
            }
        }
        for ack in acks {
            self.enqueue(ack);
        }
    }

    pub(super) fn heartbeat(&mut self, now_us: u64) {
        self.next_heartbeat = now_us + u64::from(self.config.heartbeat_ms) * 1000;
        if !crate::heap::room() {
            self.unsent = self.unsent.saturating_add(1);
            return;
        }
        self.heartbeat_seq += 1;
        let (epoch, mode) = self
            .view
            .as_ref()
            .map_or((Epoch(0), Mode::Disarmed), |s| (s.epoch, s.mode));
        let edges = &self.edges;
        let beat = &mut self.beat;
        beat.epoch = epoch;
        beat.mode = mode;
        beat.seq = self.heartbeat_seq;
        beat.t1_ns = ns(now_us);
        beat.previous = self.previous.take();
        beat.last_chunk_accepted = self.last_accepted;
        beat.last_chunk_applied = self.applied;
        beat.queue_depth = edges
            .iter()
            .map(|e| u32::try_from(e.core.queue_depth()).unwrap_or(u32::MAX))
            .sum();
        beat.chunks_accepted = self.accepted;
        beat.datagram = self.datagram.as_ref().map(DatagramLink::stats);
        let rejected = || {
            Rejection::ALL.iter().filter_map(|r| {
                let n = edges.iter().map(|e| e.core.rejected(*r)).sum::<u64>();
                (n > 0).then_some((*r, n))
            })
        };
        let refused = || edges.iter().filter_map(|e| e.core.clock_refused().cloned());
        let timing = || edges.iter().flat_map(|e| e.core.timing().copied());
        if !refill(&mut beat.rejected, rejected)
            || !refill(&mut beat.clock_refused, refused)
            || !refill(&mut beat.chunk_timing, timing)
        {
            self.unsent = self.unsent.saturating_add(1);
            return;
        }
        let Some(link) = self.link.as_mut() else {
            return;
        };
        if let Ok(sealed) = link.heartbeat(&self.routes.heartbeat, &self.beat) {
            self.out.push(Action::Publish {
                class: CLASS_CONTROL,
                key: self.routes.heartbeat.clone(),
                payload: sealed,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_gate_admits_its_rate_with_a_burst_of_two() {
        let mut gate = Gate::new(10.0);
        let admitted = (0..100_u64).filter(|i| gate.admit(i * 10_000)).count();
        assert!((10..=12).contains(&admitted), "{admitted} of 100 at 100 Hz");
        let mut gate = Gate::new(30.0);
        let admitted = (0..300_u64)
            .filter(|i| gate.admit(i * 33_334 + if i % 2 == 0 { 2_000 } else { 0 }))
            .count();
        assert_eq!(admitted, 300);
    }

    #[test]
    fn an_outlet_follows_its_plan_within_the_send_ceiling() {
        let offered =
            |outlet: &mut Outlet| (0..50_u64).filter(|i| outlet.admit(i * 20_000)).count();
        let mut outlet = Outlet::default();
        outlet.install(0, None, None, false);
        assert!((10..=12).contains(&offered(&mut outlet)));
        let mut outlet = Outlet::default();
        outlet.install(1, Some(Plan::Every), None, false);
        assert_eq!(offered(&mut outlet), 50);
        let mut outlet = Outlet::default();
        outlet.install(1, Some(Plan::Latest { hz: 10.0 }), None, false);
        assert!((10..=12).contains(&offered(&mut outlet)));
        assert_eq!(outlet.revision, 1);
        let mut outlet = Outlet::default();
        outlet.install(1, Some(Plan::Latest { hz: 40.0 }), Some(10.0), false);
        assert!((10..=12).contains(&offered(&mut outlet)));
        let mut outlet = Outlet::default();
        outlet.install(2, Some(Plan::Every), Some(10.0), false);
        assert!((10..=12).contains(&offered(&mut outlet)));
        let mut outlet = Outlet::default();
        outlet.install(3, Some(Plan::Latest { hz: 1.0 }), None, true);
        assert_eq!(offered(&mut outlet), 50);
    }
}
