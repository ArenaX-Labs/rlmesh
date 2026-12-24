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
use crate::edge::core::{EdgeConfig, EdgeStats, EdgeTick, Rest};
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

    /// Whether the command that the last [`Self::due`] gave for `path`'s group may still go to its
    /// motor. A loop with several parts asks right before each write: a stop may have come since.
    pub fn counts(&self, path: &str) -> Result<bool, SessionError> {
        Ok(self.edges[self.edge_index(path)?].counts())
    }

    /// The command that the last [`Self::due`] gave for `path`'s group did not go to its motor,
    /// because it no longer [counts](Self::counts): a hold then repeats the one before it.
    pub fn take_back(&self, path: &str) -> Result<(), SessionError> {
        self.edges[self.edge_index(path)?].take_back();
        Ok(())
    }

    /// What a control loop has to make safe: the parts whose last command still stands, no safe
    /// behaviour having followed it, and in an e-stop, for a loop that reports it
    /// ([`Self::reports_safe`]), every part whose safe function has not worked since it began.
    pub fn standing(&self) -> Vec<String> {
        let parts = self.edges.iter().flat_map(Edge::standing);
        parts
            .filter_map(|part| self.path_of(part).map(str::to_string))
            .collect()
    }

    /// A control loop begins (`true`) that says of each part whether its own safe function worked
    /// ([`Self::made_safe`]), or ends. Meanwhile an e-stop is confirmed for a part only once that
    /// function has worked. Without it, a second [`Self::due`] in the e-stop confirms that the
    /// loop was told and came back.
    pub fn reports_safe(&self, reports: bool) {
        for edge in &self.edges {
            edge.reports_safe(reports);
        }
    }

    /// What a loop that reports has to make safe as it begins and as it ends: what
    /// [`Self::standing`] says once an e-stop that no tick has seen yet is taken up, and the parts
    /// that this robot, or an earlier process of its name, left with before it was back.
    pub fn owed(&self) -> Vec<String> {
        for edge in &self.edges {
            edge.see_stop();
        }
        let mut owed = self.standing();
        let safe = self.at(Rest::Safe);
        let me = self.participant.id();
        let left = self.participant.authority().and_then(|view| {
            let device = view.participant(me)?.device.clone();
            let mut left = view.left.into_iter();
            left.find(|l| &l.robot == me && l.device == device)
        });
        for path in left.into_iter().flat_map(|l| l.parts) {
            let mine = self.edge_of.contains_key(&path);
            if mine && !owed.contains(&path) && !safe.contains(&path) {
                owed.push(path);
            }
        }
        owed
    }

    /// The safe function of the part at `path` has returned: it `worked`, or the part may still
    /// move.
    pub fn made_safe(&self, path: &str, worked: bool) -> Result<(), SessionError> {
        let edge = &self.edges[self.edge_index(path)?];
        if let Some(part) = self.part(path) {
            edge.made_safe(part.channel, worked);
        }
        Ok(())
    }

    fn at(&self, rest: Rest) -> Vec<String> {
        let parts = self.edges.iter().flat_map(Edge::rests);
        parts
            .filter(|(_, r)| *r == rest)
            .filter_map(|(part, _)| self.path_of(part).map(str::to_string))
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

    #[cfg(test)]
    fn suspend(&self) {
        self.edges.iter().for_each(Edge::suspend);
    }

    pub fn edge_stats(&self, path: &str) -> Result<EdgeStats, SessionError> {
        Ok(self.edges[self.edge_index(path)?].stats())
    }

    /// Detaches (releasing nothing: an embodiment holds no leases) and
    /// closes, after the edges and publishers are undeclared. The host is told which parts were
    /// not made safe, and names them to whoever e-stops the session.
    pub async fn detach(self) -> Result<(), SessionError> {
        let mut moving = self.at(Rest::Moving);
        moving.extend(self.at(Rest::Told));
        let safe = self.at(Rest::Safe);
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
        participant.leave(moving, safe).await
    }
}

#[cfg(test)]
mod tests;
