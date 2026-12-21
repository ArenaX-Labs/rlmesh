use alloc::string::ToString;
use alloc::vec::Vec;

use rlmesh_protocol::auth::LinkError;
use rlmesh_protocol::auth::keyring::KeyError;
use rlmesh_protocol::edge::{EdgeConfig, EdgeCore, EdgeTick, Rejection};
use rlmesh_protocol::wire::{
    ChunkTiming, Command, Epoch, Mode, PartSpec, ParticipantId, Reason, ReasonCode, Sample,
};

use super::datagram::DownRoute;
use super::publish::{Published, send};
use super::{Action, Dropped, Received, Robot, SUB_COMMANDS, class_of, ns};

/// One control tick of a part's command group: `rlmesh-protocol`'s [`EdgeTick`], with the part it
/// concerns as an index into the map.
#[derive(Debug, Clone)]
pub struct Tick {
    /// The edge's tick, its action's value ending at the command's last field.
    pub tick: EdgeTick,
    /// The part the tick concerns (the active or last-driven member).
    pub part: Option<usize>,
}

pub(super) struct Edge {
    pub(super) core: EdgeCore,
    latches_seen: u64,
    refused: u64,
    last_refusal: Option<(Rejection, i64)>,
}

impl Edge {
    fn refused(&mut self, reason: Rejection, now: i64) {
        self.refused += 1;
        self.last_refusal = Some((reason, now));
    }
}

#[derive(Clone, Copy)]
struct Latch {
    latches: u64,
    code: ReasonCode,
    latched: bool,
}

fn apply_latch(edge: &mut Edge, latch: Latch) {
    if edge.latches_seen != latch.latches {
        edge.latches_seen = latch.latches;
        edge.core.set_local_estop(Some(latch.code));
    }
    edge.core
        .set_local_estop(latch.latched.then_some(latch.code));
}

impl Robot {
    /// Latches this robot's e-stop for its own stop (`ESTOP_LOCAL`): an e-stop pin.
    pub fn estop(&mut self, reason: &str, now_us: u64) {
        self.latch(Reason {
            code: ReasonCode::EstopLocal,
            by: self.config.name.to_string(),
            detail: reason.to_string(),
            at_ns: ns(now_us),
            ..Reason::default()
        });
    }

    /// Clears the e-stop latch: the only way to, since no wire path clears it. The host is told
    /// too when only it is still stopped: a latch cleared while the robot was away.
    pub fn clear_estop(&mut self) {
        let stopped = self.view.as_ref().is_some_and(|v| v.mode == Mode::Estop);
        if self.estop.take().is_some() {
            self.queue.push_back(Command::Clear);
        } else if stopped {
            self.enqueue(Command::Clear);
        }
    }

    /// Why the e-stop is latched, while it is.
    pub fn estop_reason(&self) -> Option<&Reason> {
        self.estop.as_ref()
    }

    /// Chunks the edges accepted, over every attach.
    pub fn chunks_accepted(&self) -> u64 {
        self.accepted
    }

    /// How part `part`'s chunks arrived this attach: `None` for a part that takes no
    /// commands, or before the robot runs.
    pub fn chunk_timing(&self, part: usize) -> Option<ChunkTiming> {
        let channel = self.parts.get(part)?.channel;
        let edge = self.edges.get((*self.edge_of.get(part)?)?)?;
        edge.core.timing().find(|t| t.channel == channel).copied()
    }

    /// Chunks the edges refused, this attach.
    pub fn chunks_refused(&self) -> u64 {
        self.edges.iter().map(|e| e.refused).sum()
    }

    /// Why the most recent chunk refused this attach was.
    pub fn last_refusal(&self) -> Option<Rejection> {
        self.edges
            .iter()
            .filter_map(|e| e.last_refusal)
            .max_by_key(|(_, at)| *at)
            .map(|(reason, _)| reason)
    }

    /// Chunks refused this attach for `reason`.
    pub fn refusals(&self, reason: Rejection) -> u64 {
        self.edges.iter().map(|e| e.core.rejected(reason)).sum()
    }

    /// Chunks refused for `reason` over every attach, this one included.
    pub fn refusals_total(&self, reason: Rejection) -> u64 {
        self.refused_before
            .get(reason.index())
            .copied()
            .unwrap_or(0)
            + self.refusals(reason)
    }

    /// Chunks the edges refused over every attach, this one included.
    pub fn chunks_refused_total(&self) -> u64 {
        self.refused_before.iter().sum::<u64>() + self.chunks_refused()
    }

    pub(super) fn retire_edges(&mut self) {
        if self.edges.is_empty() {
            return;
        }
        if self.refused_before.is_empty() {
            self.refused_before = alloc::vec![0; Rejection::ALL.len()];
        }
        for edge in &self.edges {
            for (total, reason) in self.refused_before.iter_mut().zip(Rejection::ALL) {
                *total += edge.core.rejected(reason);
            }
        }
    }

    /// One control tick of part `part`'s command group at `now_us`: what to dispatch, hold,
    /// or the safe behaviour to run. Out of a session no edge can say, so a group that has
    /// applied a command answers its safe behaviour until the robot joins again, and its first
    /// tick after that is the safe behaviour too ([`EdgeCore::owe_safe`]). A latched e-stop is
    /// answered in every state. `None` is only for a part that takes no commands, or one
    /// nothing has driven yet while the robot isn't running.
    pub fn tick(&mut self, part: usize, now_us: u64) -> Option<Tick> {
        if let Some(at) = self.ticked.get_mut(part) {
            *at = Some(now_us);
        }
        let now = ns(now_us);
        let Some(index) = self.edge_of.get(part).copied().flatten() else {
            return self.at_rest(part);
        };
        let latch = self.latch_now();
        let edge = self.edges.get_mut(index)?;
        apply_latch(edge, latch);
        let mut tick = edge.core.tick(now, self.view.as_ref(), self.observed_ns);
        let epoch = self.view.as_ref().map_or(Epoch(0), |s| s.epoch);
        for sample in &tick.applied {
            let Some(stream) = self
                .parts
                .iter()
                .position(|p| p.channel == sample.part)
                .and_then(|i| self.applied_streams.get(i))
                .and_then(Option::as_ref)
            else {
                continue;
            };
            let index = self.parts.iter().position(|p| p.channel == sample.part);
            if let Some(counted) = index.and_then(|i| self.streamed.get_mut(i)) {
                counted[1].offered += 1;
            }
            let outlet = self.seqs.entry(stream.spec.channel).or_default();
            if !outlet.admit(now_us) {
                continue;
            }
            if !crate::heap::room() {
                self.unsent = self.unsent.saturating_add(1);
                continue;
            }
            let sealed = Sample {
                channel: stream.spec.channel,
                epoch,
                seq: outlet.next_seq(),
                capture_ns: now,
                publish_ns: now,
                tick: 0,
                payload: sample.value.clone(),
                applied: Some(sample.applied),
            };
            if let Some(link) = self.link.as_mut()
                && let Ok(payload) = link.seal_sample(&stream.key, &sealed, true)
            {
                let route = self
                    .datagram
                    .as_ref()
                    .and_then(|d| d.up_route(stream.spec.channel));
                self.out
                    .push(send(&mut self.datagram, route, stream, payload));
                if let Some(counted) = index.and_then(|i| self.streamed.get_mut(i)) {
                    counted[1].sent += 1;
                }
            }
        }
        if let Some(action) = &tick.action {
            self.applied = action.chunk.seq;
        }
        if let Some((_, cause)) = tick.report {
            let fell = tick.channel.and_then(|c| self.part_of(c));
            let part = fell.and_then(|i| self.parts.get(i));
            let part = part.map(PartSpec::qualified).unwrap_or_default();
            self.enqueue(Command::EnterSafe {
                reason: alloc::format!("{part}: {cause}"),
                code: cause.code(),
            });
        }
        let part = tick.channel.and_then(|c| self.part_of(c));
        if let Some(action) = &mut tick.action
            && let Some(Some(len)) = part.and_then(|part| self.command_len.get(part))
        {
            action.value.truncate(*len);
        }
        Some(Tick { tick, part })
    }

    /// The robot finished the handover of `part`'s group: it may dispatch again.
    pub fn handover_done(&mut self, part: usize) {
        if let Some(Some(index)) = self.edge_of.get(part)
            && let Some(edge) = self.edges.get_mut(*index)
        {
            edge.core.handover_done();
        }
    }

    #[inline(never)]
    pub(super) fn chunk(&mut self, index: usize, msg: Vec<u8>, now: i64) -> bool {
        let (Some(key), Some(link)) = (self.command_keys.get(index), self.link.as_mut()) else {
            return false;
        };
        let chunk = match link.open_chunk(key, msg) {
            Ok(chunk) => chunk,
            Err(err) => {
                let why = Dropped::of(&err);
                self.drop(Received::Chunk, why);
                let rejection = match why {
                    Dropped::Malformed | Dropped::TooLarge | Dropped::NoMemory
                        if matches!(err, LinkError::Key(KeyError::Wire(_))) =>
                    {
                        Rejection::Malformed
                    }
                    _ => Rejection::Unauthenticated,
                };
                let channel = self.parts.get(index).map(|p| p.channel);
                if let (Some(Some(edge)), Some(channel)) = (
                    self.edge_of
                        .get(index)
                        .map(|e| e.and_then(|i| self.edges.get_mut(i))),
                    channel,
                ) {
                    edge.core.count_unread(channel, rejection);
                    edge.refused(rejection, now);
                }
                let now_us = u64::try_from(now / 1000).unwrap_or(0);
                self.missing_key(&err, now_us);
                return false;
            }
        };
        let latch = self.latch_now();
        let Some(Some(edge)) = self
            .edge_of
            .get(index)
            .map(|e| e.and_then(|i| self.edges.get_mut(i)))
        else {
            return true;
        };
        apply_latch(edge, latch);
        let seq = chunk.seq;
        match edge
            .core
            .accept(chunk, now, self.view.as_ref(), self.observed_ns)
        {
            Ok(outcome) if outcome.no_memory > 0 => self.drop(Received::Chunk, Dropped::NoMemory),
            Ok(_) => {
                self.accepted += 1;
                self.last_accepted = seq;
            }
            Err(reason) => edge.refused(reason, now),
        }
        true
    }

    pub(super) fn latch(&mut self, reason: Reason) {
        if self.estop.is_some() {
            return;
        }
        let origin = (reason.code == ReasonCode::EstopSignal)
            .then(|| ParticipantId::new(&reason.by).ok())
            .flatten();
        self.queue.push_back(Command::Estop {
            reason: reason.detail.clone(),
            code: reason.code,
            origin,
            at_ns: reason.at_ns,
        });
        self.last_code = reason.code;
        for rest in &mut self.rest {
            rest.stopped = Some(reason.code);
        }
        self.estop = Some(reason);
        self.latches += 1;
    }

    /// Has every edge take in the latch as it stands, a stop set and cleared since its last
    /// tick included.
    pub(super) fn see_latch(&mut self) {
        let latch = self.latch_now();
        for edge in &mut self.edges {
            apply_latch(edge, latch);
        }
    }

    fn latch_now(&self) -> Latch {
        Latch {
            latches: self.latches,
            code: self.last_code,
            latched: self.estop.is_some(),
        }
    }

    pub(super) fn build_edges(&mut self, declared: &[PartSpec]) -> bool {
        let me = &self.config.name;
        let mut parts = Vec::with_capacity(self.paths.len());
        for path in &self.paths {
            match declared
                .iter()
                .find(|p| &p.owner == me && p.path.as_str() == path)
            {
                Some(part) => parts.push(part.clone()),
                None => return false,
            }
        }
        let mut edges: Vec<Edge> = Vec::new();
        let mut edge_of = alloc::vec![None; parts.len()];
        for (i, part) in parts.iter().enumerate() {
            let Some(command) = &part.command else {
                continue;
            };
            if edge_of[i].is_some() {
                continue;
            }
            let members: Vec<usize> = match &command.group {
                Some(group) => parts
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| {
                        p.command
                            .as_ref()
                            .is_some_and(|c| c.group.as_deref() == Some(group))
                    })
                    .map(|(j, _)| j)
                    .collect(),
                None => alloc::vec![i],
            };
            let specs = members.iter().map(|&j| parts[j].clone()).collect();
            let Ok(mut core) = EdgeCore::new(specs, me.clone(), EdgeConfig::default()) else {
                return false;
            };
            if let Some(driven) = self.driven(i).and_then(|j| parts.get(j)) {
                core.owe_safe(driven.channel);
            }
            if let Some(code) = self.rest.get(i).and_then(|r| r.stopped) {
                core.stop(code);
            }
            for &j in &members {
                edge_of[j] = Some(edges.len());
            }
            edges.push(Edge {
                core,
                latches_seen: self.latches,
                refused: 0,
                last_refusal: None,
            });
        }
        let routes = self
            .datagram
            .as_ref()
            .and(self.view.as_ref())
            .and_then(|v| v.datagram.clone())
            .unwrap_or_default();
        let mut down = Vec::new();
        for (i, part) in parts.iter().enumerate() {
            if part.command.is_none() || self.subscribed[i] {
                continue;
            }
            if let Some(route) = routes.down(part.channel) {
                down.push(DownRoute { route, part: i });
                continue;
            }
            let Ok(sub) = u8::try_from(usize::from(SUB_COMMANDS) + i) else {
                return false;
            };
            self.subscribed[i] = true;
            self.out.push(Action::Subscribe {
                class: class_of(part.priority),
                sub,
                key: self.keys.commands(me, part.path.as_str()),
            });
        }
        self.samples = parts
            .iter()
            .map(|p| Some(Published::new(&self.keys, me, p.stream().ok()?)))
            .collect();
        self.applied_streams = parts
            .iter()
            .map(|p| Some(Published::new(&self.keys, me, p.applied_stream()?.ok()?)))
            .collect();
        self.command_keys = parts
            .iter()
            .map(|p| self.keys.commands(me, p.path.as_str()))
            .collect();
        let up = self
            .samples
            .iter()
            .chain(&self.applied_streams)
            .flatten()
            .filter_map(|s| Some((s.spec.channel, routes.up(s.spec.channel)?)))
            .collect::<Vec<_>>();
        if let Some(link) = self.datagram.as_mut()
            && (!down.is_empty() || !up.is_empty())
        {
            link.probe = routes.probe;
            link.down = down;
            link.up = up;
            link.active = true;
            link.open = true;
            link.next_probe = 0;
            self.out.push(Action::DatagramOpen { port: link.port });
        }
        self.parts = parts;
        self.retire_edges();
        self.edges = edges;
        self.edge_of = edge_of;
        self.tick_periods = self
            .parts
            .iter()
            .map(|p| u64::try_from(p.control_period().as_micros()).unwrap_or(u64::MAX))
            .collect();
        self.command_len = self
            .parts
            .iter()
            .map(|p| p.command.as_ref()?.layout().ok()?.unpadded())
            .collect();
        self.seqs.clear();
        true
    }
}
