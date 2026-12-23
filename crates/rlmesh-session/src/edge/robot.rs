//! Nothing calls into the robot's code from another thread: a handover comes back with the tick.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use crate::spec::normalise::authored_paths;
use crate::wire::{ChannelId, PartSpec};
use crate::{ClearAnswer, ImagePublisher, Offer, Participant, SamplePublisher, SessionError};
use bytes::Bytes;

#[cfg(doc)]
use crate::edge::core::EdgeCore;
use crate::edge::core::{EdgeConfig, EdgeStats, EdgeTick};
use crate::edge::error::EdgeError;
use crate::edge::queue::QueuedAction;
use crate::edge::runtime::Edge;
use crate::wire::EdgeMode;

enum Outlet {
    Sample(SamplePublisher),
    Image(ImagePublisher),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Handover {
    pub group: String,
    pub from: String,
    pub to: String,
}

#[derive(Clone, Debug)]
pub struct Due {
    /// The group's active or last-driven member.
    pub path: String,
    pub mode: EdgeMode,
    pub action: Option<QueuedAction>,
    /// The declared behaviour to run now.
    pub safe: Option<Arc<str>>,
    /// Switch the control mode, then call `handover_done`: the group dispatches nothing until then.
    pub handover: Option<Handover>,
}

pub struct Published {
    owner: crate::wire::ParticipantId,
    parts: Vec<PartSpec>,
    paths: BTreeMap<ChannelId, String>,
    outlets: BTreeMap<String, Outlet>,
    name: AtomicU8,
}

const HELD: u8 = 0;
/// Another process has it, and a part this one drove is still owed its safe behaviour.
const LOST: u8 = 1;
/// Another process has it, and every call says so.
const TOLD: u8 = 2;

impl Published {
    /// Publishers exist from the start: no lease is granted before their plans are installed.
    pub async fn declare(
        participant: &Participant,
        robot_json: &str,
    ) -> Result<Self, SessionError> {
        let authored = authored_paths(robot_json)?;
        let view = participant.declare_parts(robot_json).await?;
        let me = participant.id().clone();
        let mut parts: Vec<PartSpec> = view
            .parts
            .iter()
            .filter(|p| p.owner == me)
            .cloned()
            .collect();
        let position: BTreeMap<&str, usize> = authored
            .iter()
            .enumerate()
            .map(|(i, path)| (path.as_str(), i))
            .collect();
        parts.sort_by_key(|p| position.get(p.path.as_str()).copied().unwrap_or(usize::MAX));
        let mut outlets = BTreeMap::new();
        for part in &parts {
            let path = part.path.to_string();
            let image = matches!(part.fields.as_slice(), [field] if field.rgb8_dims().is_some());
            let outlet = if image {
                Outlet::Image(participant.image_publisher(&path).await?)
            } else {
                Outlet::Sample(participant.publisher(&path).await?)
            };
            outlets.insert(path, outlet);
        }
        Ok(Self {
            owner: me,
            paths: parts
                .iter()
                .map(|p| (p.channel, p.path.to_string()))
                .collect(),
            parts,
            outlets,
            name: AtomicU8::new(HELD),
        })
    }

    pub fn parts(&self) -> &[PartSpec] {
        &self.parts
    }

    pub fn part(&self, path: &str) -> Option<&PartSpec> {
        self.parts.iter().find(|p| p.path.as_str() == path)
    }

    pub fn path_of(&self, channel: ChannelId) -> Option<&str> {
        self.paths.get(&channel).map(String::as_str)
    }

    /// `None` when the plan coalesced it, or an image went to its encoder.
    pub fn publish(
        &self,
        path: &str,
        capture_ns: i64,
        fields: &[&[u8]],
    ) -> Result<Option<u64>, SessionError> {
        let outlet = self.outlet(path)?;
        if !self.open()? {
            return Ok(None);
        }
        match outlet {
            Outlet::Sample(publisher) => {
                let spec = publisher.spec();
                let packed =
                    spec.layout
                        .pack(fields)
                        .map_err(|reason| SessionError::InvalidValue {
                            part: spec.qualified(),
                            reason,
                        })?;
                publisher.publish(capture_ns, Bytes::from(packed))
            }
            Outlet::Image(publisher) => match fields {
                [rgb] => publisher.offer(capture_ns, rgb).map(|offer| match offer {
                    Offer::Queued { .. } | Offer::OverBudget | Offer::Coalesced => None,
                }),
                _ => Err(SessionError::InvalidValue {
                    part: publisher.spec().qualified(),
                    reason: format!("{} fields for an image", fields.len()),
                }),
            },
        }
    }

    pub fn publish_packed(
        &self,
        path: &str,
        capture_ns: i64,
        value: Bytes,
    ) -> Result<Option<u64>, SessionError> {
        let outlet = self.outlet(path)?;
        if !self.open()? {
            return Ok(None);
        }
        match outlet {
            Outlet::Sample(publisher) => publisher.publish(capture_ns, value),
            Outlet::Image(_) => self.publish(path, capture_ns, &[&value]),
        }
    }

    pub fn publish_jpeg(
        &self,
        path: &str,
        capture_ns: i64,
        jpeg: Bytes,
    ) -> Result<(), SessionError> {
        let outlet = self.outlet(path)?;
        if !self.open()? {
            return Ok(());
        }
        match outlet {
            Outlet::Image(publisher) => publisher.offer_jpeg(capture_ns, jpeg).map(|_| ()),
            Outlet::Sample(publisher) => Err(SessionError::WrongChannel {
                part: publisher.spec().qualified(),
                reason: "not a camera".into(),
            }),
        }
    }

    /// Once another process has the name: an error only when no part is owed its safe behaviour.
    fn open(&self) -> Result<bool, SessionError> {
        match self.name.load(Ordering::Acquire) {
            HELD => Ok(true),
            LOST => Ok(false),
            _ => Err(SessionError::TakenOver(self.owner.to_string())),
        }
    }

    fn outlet(&self, path: &str) -> Result<&Outlet, SessionError> {
        self.outlets
            .get(path)
            .ok_or_else(|| SessionError::UnknownPart(format!("{}:{path}", self.owner)))
    }
}

pub struct Robot {
    participant: Participant,
    published: Published,
    edges: Vec<Edge>,
    edge_of: BTreeMap<String, usize>,
}

impl Robot {
    pub async fn declare(
        participant: Participant,
        robot_json: &str,
        config: EdgeConfig,
    ) -> Result<Self, EdgeError> {
        let published = Published::declare(&participant, robot_json).await?;
        let parts = &published.parts;
        let mut edges: Vec<Edge> = Vec::new();
        let mut edge_of = BTreeMap::new();
        for part in parts.iter().filter(|p| p.command.is_some()) {
            let path = part.path.to_string();
            if edge_of.contains_key(&path) {
                continue;
            }
            let edge = Edge::attach(&participant, &path, config, None).await?;
            let index = edges.len();
            for channel in edge.channels() {
                if let Some(member) = parts.iter().find(|p| p.channel == *channel) {
                    edge_of.insert(member.path.to_string(), index);
                }
            }
            edges.push(edge);
        }
        Ok(Self {
            participant,
            published,
            edges,
            edge_of,
        })
    }

    pub fn participant(&self) -> &Participant {
        &self.participant
    }

    pub fn published(&self) -> &Published {
        &self.published
    }

    pub fn parts(&self) -> &[PartSpec] {
        self.published.parts()
    }

    pub fn part(&self, path: &str) -> Option<&PartSpec> {
        self.published.part(path)
    }

    pub fn path_of(&self, channel: ChannelId) -> Option<&str> {
        self.published.path_of(channel)
    }

    pub fn publish(
        &self,
        path: &str,
        capture_ns: i64,
        fields: &[&[u8]],
    ) -> Result<Option<u64>, SessionError> {
        self.published.publish(path, capture_ns, fields)
    }

    pub fn publish_packed(
        &self,
        path: &str,
        capture_ns: i64,
        value: Bytes,
    ) -> Result<Option<u64>, SessionError> {
        self.published.publish_packed(path, capture_ns, value)
    }

    pub fn publish_jpeg(
        &self,
        path: &str,
        capture_ns: i64,
        jpeg: Bytes,
    ) -> Result<(), SessionError> {
        self.published.publish_jpeg(path, capture_ns, jpeg)
    }

    fn edge_index(&self, path: &str) -> Result<usize, SessionError> {
        self.edge_of
            .get(path)
            .copied()
            .ok_or_else(|| match self.part(path) {
                Some(part) => SessionError::WrongChannel {
                    part: part.qualified(),
                    reason: "not a commandable part".into(),
                },
                None => SessionError::UnknownPart(format!("{}:{path}", self.participant.id())),
            })
    }

    /// Once per tick per group. A motor keeps its last command: its safe behaviour precedes `None`.
    pub fn due(&self, path: &str) -> Result<Option<Due>, SessionError> {
        self.due_at(path, self.participant.clock().now_ns())
    }

    pub fn due_at(&self, path: &str, now_ns: i64) -> Result<Option<Due>, SessionError> {
        let tick = self.edges[self.edge_index(path)?].tick_at(now_ns);
        let due = self.due_of(tick);
        self.settle_name();
        if due.is_none() {
            self.published.open()?;
        }
        Ok(due)
    }

    /// What a control loop that ends has to stop.
    pub fn standing(&self) -> Vec<String> {
        let parts = self.edges.iter().filter_map(Edge::standing);
        parts
            .filter_map(|part| self.path_of(part).map(str::to_string))
            .collect()
    }

    fn due_of(&self, tick: EdgeTick) -> Option<Due> {
        if tick.action.is_none() && tick.safe_behavior.is_none() && tick.handover.is_none() {
            return None;
        }
        let path_of = |c: ChannelId| self.path_of(c).map(str::to_string).unwrap_or_default();
        Some(Due {
            path: tick.channel.map(path_of).unwrap_or_default(),
            mode: tick.mode,
            action: tick.action,
            safe: tick.safe_behavior,
            handover: tick.handover.map(|h| Handover {
                group: h.group,
                from: path_of(h.from),
                to: path_of(h.to),
            }),
        })
    }

    /// Before any tick: each group `before` drove brakes here first, and `before` drives no more.
    pub fn follow(&self, before: &Robot) {
        for edge in &before.edges {
            let path = edge.channels().iter().find_map(|c| before.path_of(*c));
            let next = path.and_then(|path| self.edges.get(*self.edge_of.get(path)?));
            match next {
                Some(next) => edge.hand_to(next, |part| {
                    self.part(before.path_of(part)?).map(|p| p.channel)
                }),
                None => {
                    edge.retire();
                }
            }
        }
    }

    /// The error comes after the last safe behaviour: a loop may end at it.
    pub fn give_up(&self) {
        self.retire();
        // After the retire: who reads LOST also sees what each edge owes.
        self.published.name.store(LOST, Ordering::Release);
        self.settle_name();
    }

    fn settle_name(&self) {
        let name = &self.published.name;
        if name.load(Ordering::Acquire) == LOST && !self.edges.iter().any(Edge::owes_safe) {
            name.store(TOLD, Ordering::Release);
        }
    }

    /// What the loop is still owed: per driven group, its paths and its safe behaviour.
    pub fn retire(&self) -> Vec<(Vec<String>, Due)> {
        self.edges
            .iter()
            .filter_map(|edge| {
                let (part, safe) = edge.retire()?;
                let members = edge.channels().iter().filter_map(|c| self.path_of(*c));
                let due = Due {
                    path: self.path_of(part)?.to_string(),
                    mode: EdgeMode::Safe,
                    action: None,
                    safe: Some(safe),
                    handover: None,
                };
                Some((members.map(str::to_string).collect(), due))
            })
            .collect()
    }

    pub fn handover_done(&self, path: &str) -> Result<(), SessionError> {
        self.edges[self.edge_index(path)?].handover_done();
        Ok(())
    }

    /// From any thread, with no network: the next `due` of every group returns Estop.
    pub fn estop(&self, reason: impl Into<String>) {
        self.participant.latch_estop(reason);
    }

    /// The session stays in ESTOP until it is disarmed and armed. The host may refuse.
    pub fn clear_estop(&self) -> ClearAnswer {
        self.participant.clear_estop()
    }

    pub fn edge_stats(&self, path: &str) -> Result<EdgeStats, SessionError> {
        Ok(self.edges[self.edge_index(path)?].stats())
    }

    pub async fn detach(self) -> Result<(), SessionError> {
        let Self {
            participant,
            published,
            edges,
            ..
        } = self;
        // The edges and publishers go before the detach, which removes their channels.
        drop(edges);
        let held = published.name.load(Ordering::Acquire) == HELD;
        drop(published);
        if !held {
            // The host has forgotten this one: there is nothing to detach.
            participant.close().await;
            return Ok(());
        }
        participant.detach().await
    }
}
