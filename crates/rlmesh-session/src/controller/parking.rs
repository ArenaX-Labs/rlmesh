use std::sync::atomic::Ordering;

use crate::wire::version::LEASE_HANDBACK;
use crate::wire::{
    AuthoritySnapshot, ChannelId, Command, CtlError, CtlReply, CtlStatus, Lease, LeaseToken,
    ParticipantId, PriorityClass, ReasonCode,
};
use tracing::{info, warn};

use crate::error::SessionError;
use crate::participant::Participant;
use crate::schedule::RunEvent;

use super::Controller;
use super::leases::Leases;
use super::status::push_event;

/// A part a higher class took from a controller. The controller commands none of its parts until
/// the part is handed back or [`Controller::resume`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Parked {
    /// The part, `robot:path`.
    pub part: String,
    /// Who took it.
    pub by: ParticipantId,
    /// Its class.
    pub priority: PriorityClass,
}

impl Parked {
    /// What happened, and the call that resumes it.
    pub fn message(&self) -> String {
        format!(
            "{} was taken by {} ({}): this controller commands none of its parts until it is \
             handed back or the controller resumed",
            self.part, self.by, self.priority
        )
    }
}

/// Parts [`Controller::release_to`] handed back to the controller its leases
/// took them from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandBack {
    /// That controller.
    pub to: ParticipantId,
    /// The parts, `robot:path`.
    pub parts: Vec<String>,
    /// Whether it held every one of them again within the wait.
    pub taken: bool,
}

#[derive(Clone, Debug)]
pub(super) struct Taken {
    pub(super) token: LeaseToken,
    holder: ParticipantId,
    priority: PriorityClass,
}

/// Another holder of one of a controller's parts, of its class or a higher one.
#[derive(Clone, Debug)]
pub(super) struct HeldBy {
    part: String,
    pub(super) lease: Lease,
    pub(super) higher: bool,
}

impl HeldBy {
    /// Why a run that waits behind nobody ends.
    pub(super) fn refusal(&self) -> String {
        format!(
            "{} is held by {} ({}), and a run waits behind nobody: stop that one first",
            self.part, self.lease.holder, self.lease.priority
        )
    }
}

#[cfg(test)]
impl HeldBy {
    pub(super) fn test(higher: bool) -> Self {
        Self {
            part: "arm".into(),
            lease: Lease {
                channel: ChannelId(1),
                holder: ParticipantId::new("someone").expect("id"),
                priority: PriorityClass::Model,
                token: LeaseToken(9),
                ttl_ns: 0,
                granted_ns: 0,
                expires_ns: 0,
                binding: crate::wire::Fingerprint::from(1),
                key_id: 0,
            },
            higher,
        }
    }
}

/// How long a higher class kept the binding's parts from a run.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Over {
    /// Since when: a higher class took one of the parts, and they are not all held again yet.
    pub(super) since_ns: Option<i64>,
    total_ns: i64,
}

impl Over {
    pub(super) fn total_ns(&self, now_ns: i64) -> i64 {
        self.total_ns + self.since_ns.map_or(0, |since| (now_ns - since).max(0))
    }

    pub(super) fn end(&mut self, now_ns: i64) {
        *self = Self {
            since_ns: None,
            total_ns: self.total_ns(now_ns),
        };
    }
}

impl Leases {
    /// Starts counting a run's parked time, from now when it begins parked.
    pub(super) fn begin_run(&self, now_ns: i64) {
        let parked = !self.parked().is_empty();
        *self.over() = Over {
            since_ns: parked.then_some(now_ns),
            total_ns: 0,
        };
    }

    pub(super) fn end_run(&self, now_ns: i64) {
        self.over().end(now_ns);
    }

    /// Whether a higher class took one of the parts, so that the controller commands none.
    pub(super) fn taken_over(&self) -> bool {
        self.over().since_ns.is_some()
    }

    /// Gives every held lease back: each part taken from a lower class to the controller it was
    /// taken from, which resumes it, and the others plainly. One the host will not hand back is
    /// released.
    pub(super) async fn hand_back_each(
        &self,
        participant: &Participant,
    ) -> Result<(), SessionError> {
        self.want.store(false, Ordering::Relaxed);
        let mut backs: Vec<(LeaseToken, ParticipantId, Vec<ChannelId>)> = Vec::new();
        {
            let _request = self.request.lock().await;
            let taken = self.taken().clone();
            for lease in self.group().held(participant.clock().now_ns()) {
                let from = taken.get(&lease.channel).filter(|t| t.token == lease.token);
                let Some(from) = from else { continue };
                match backs
                    .iter_mut()
                    .find(|(token, to, _)| *token == lease.token && *to == from.holder)
                {
                    Some((_, _, channels)) => channels.push(lease.channel),
                    None => backs.push((lease.token, from.holder.clone(), vec![lease.channel])),
                }
            }
            for (token, to, channels) in backs {
                let command = Command::ReleaseLease {
                    channels: channels.clone(),
                    token,
                    to: Some(to.clone()),
                };
                match participant.command(command).await.map(|reply| reply.result) {
                    Ok(Ok(())) => {
                        info!(participant = %participant.id(), %to, ?channels, "handed back");
                        self.group().released(&channels);
                        self.publishers().retain(|c, _| !channels.contains(c));
                        self.taken().retain(|c, _| !channels.contains(c));
                    }
                    Ok(Err(err)) => warn!(%to, %err, "not handed back; releasing the parts"),
                    Err(err) => warn!(%to, %err, "not handed back; releasing the parts"),
                }
            }
        }
        self.release(participant).await
    }

    /// Someone else who holds one of this controller's parts, or another part of one's command
    /// group: of its class or a higher one, or, with `lower`, of any. One of a higher class is
    /// named last.
    pub(super) fn held_by(&self, participant: &Participant, lower: bool) -> Option<HeldBy> {
        let me = participant.id();
        let channels = self.group().channels();
        participant.authority_view().with(|view| {
            let view = view?;
            let class = view.participant(me)?.priority;
            let group = |c: ChannelId| {
                let part = view.part(c)?;
                Some((&part.owner, part.command.as_ref()?.group.as_ref()?))
            };
            let mine = |c: ChannelId| {
                channels.contains(&c)
                    || group(c).is_some_and(|g| channels.iter().any(|m| group(*m) == Some(g)))
            };
            let lease = view
                .leases
                .iter()
                .filter(|l| &l.holder != me && (lower || l.priority >= class) && mine(l.channel))
                .min_by_key(|l| l.priority > class)?;
            Some(HeldBy {
                part: view.part_name(lease.channel),
                lease: lease.clone(),
                higher: lease.priority > class,
            })
        })
    }

    /// A higher class took a part while this controller held no lease on it: it stands down as
    /// if the part had been taken from it.
    pub(super) fn yield_to(&self, participant: &Participant, by: &Lease) {
        let now = participant.clock().now_ns();
        self.over().since_ns.get_or_insert(now);
        self.apart.store(true, Ordering::Relaxed);
        if self.auto_resume.load(Ordering::Relaxed) {
            return;
        }
        participant.authority_view().with(|view| {
            if let Some(view) = view {
                self.park(view, by.channel, by);
            }
        });
    }

    pub(super) fn park(&self, snapshot: &AuthoritySnapshot, channel: ChannelId, by: &Lease) {
        let parts = self.with_group(snapshot, channel);
        let mut parked = self.parked();
        for part in parts {
            if parked.iter().any(|p| p.part == part) {
                continue;
            }
            parked.push(Parked {
                part,
                by: by.holder.clone(),
                priority: by.priority,
            });
        }
    }

    fn with_group(&self, snapshot: &AuthoritySnapshot, channel: ChannelId) -> Vec<String> {
        let group = |c: ChannelId| {
            let part = snapshot.part(c)?;
            Some((part.owner.clone(), part.command.as_ref()?.group.clone()?))
        };
        let taken = group(channel);
        self.group()
            .channels()
            .into_iter()
            .filter(|c| *c == channel || (taken.is_some() && group(*c) == taken))
            .map(|c| snapshot.part_name(c))
            .collect()
    }

    pub(super) fn take_hand_backs(&self, snapshot: &AuthoritySnapshot, me: &ParticipantId) {
        let seen = self.ends_seen.load(Ordering::Relaxed);
        let newest = snapshot.ended.iter().map(|e| e.reason.revision).max();
        if let Some(newest) = newest {
            self.ends_seen.fetch_max(newest, Ordering::Relaxed);
        }
        let mut resumed = Vec::new();
        for end in snapshot.ended.iter().filter(|e| {
            e.reason.revision > seen
                && e.reason.code == ReasonCode::Released
                && e.to.as_ref() == Some(me)
        }) {
            let parts = self.with_group(snapshot, end.lease.channel);
            let by = &end.lease.holder;
            self.parked().retain(|p| {
                let back = &p.by == by && parts.contains(&p.part);
                if back {
                    resumed.push(p.clone());
                }
                !back
            });
        }
        if resumed.is_empty() {
            return;
        }
        for parked in &resumed {
            info!(participant = %me, part = %parked.part, by = %parked.by, "handed back");
            push_event(
                &self.events,
                RunEvent::HandedBack {
                    part: parked.part.clone(),
                    by: parked.by.to_string(),
                    message: format!(
                        "{} was handed back by {}; this controller takes it again",
                        parked.part, parked.by
                    ),
                },
            );
        }
        self.wake.notify_one();
    }

    pub(super) fn note_taken(&self, me: &ParticipantId, reply: &CtlReply) {
        let mut taken = self.taken();
        for lease in reply.leases.iter().filter(|l| &l.holder == me) {
            if taken
                .get(&lease.channel)
                .is_some_and(|t| t.token == lease.token)
            {
                continue;
            }
            taken.remove(&lease.channel);
            let preempted = reply.state.ended.iter().rev().find(|e| {
                e.reason.code == ReasonCode::Preempted
                    && e.by
                        .as_ref()
                        .is_some_and(|by| by.channel == lease.channel && by.token == lease.token)
            });
            if let Some(end) = preempted {
                taken.insert(
                    lease.channel,
                    Taken {
                        token: lease.token,
                        holder: end.lease.holder.clone(),
                        priority: end.lease.priority,
                    },
                );
            }
        }
    }

    async fn hand_back(
        &self,
        participant: &Participant,
        to: PriorityClass,
    ) -> Result<Vec<(ParticipantId, Vec<ChannelId>)>, SessionError> {
        let _request = self.request.lock().await;
        let refuse =
            |status, message: String| Err(SessionError::Rejected(CtlError::new(status, message)));
        let view = participant.authority().ok_or(SessionError::Closed)?;
        let class = to.name();
        if !view.supports.iter().any(|f| f == LEASE_HANDBACK) {
            return refuse(
                CtlStatus::Incompatible,
                format!(
                    "the session host does not support {LEASE_HANDBACK}: it would take a \
                     hand-back as a plain release, so none was sent; release plainly and call \
                     resume() in the {class} controller's process"
                ),
            );
        }
        let held = self.group().held(participant.clock().now_ns());
        if held.is_empty() {
            return refuse(
                CtlStatus::StaleToken,
                format!("{} holds no lease to hand back", participant.id()),
            );
        }
        let mut sends: Vec<(LeaseToken, ParticipantId, Vec<ChannelId>)> = Vec::new();
        {
            let taken = self.taken();
            for lease in &held {
                let part = view.part_name(lease.channel);
                let holder = match taken.get(&lease.channel).filter(|t| t.token == lease.token) {
                    Some(t) if t.priority == to => &t.holder,
                    Some(t) => {
                        return refuse(
                            CtlStatus::InvalidRequest,
                            format!(
                                "cannot hand {part} back to a {class} controller: this controller took it \
                                 from {}, a {} controller",
                                t.holder, t.priority
                            ),
                        );
                    }
                    None => {
                        return refuse(
                            CtlStatus::InvalidRequest,
                            format!(
                                "cannot hand {part} back to a {class} controller: this controller took it \
                                 from nobody, so none is parked on it"
                            ),
                        );
                    }
                };
                if let Some(robot) = view.part(lease.channel).map(|p| &p.owner)
                    && let Some(why) = view.held_refusal(robot)
                {
                    return refuse(
                        CtlStatus::NotReady,
                        format!("cannot hand {part} back: {why}; a hand-back never clears that"),
                    );
                }
                match sends
                    .iter_mut()
                    .find(|(t, h, _)| *t == lease.token && h == holder)
                {
                    Some((_, _, channels)) => channels.push(lease.channel),
                    None => sends.push((lease.token, holder.clone(), vec![lease.channel])),
                }
            }
        }
        let wanted = self.want.swap(false, Ordering::Relaxed);
        let mut handed: Vec<(ParticipantId, Vec<ChannelId>)> = Vec::new();
        for (token, holder, channels) in sends {
            let command = Command::ReleaseLease {
                channels: channels.clone(),
                token,
                to: Some(holder.clone()),
            };
            let refused = match participant.command(command).await {
                Ok(reply) => reply.result.err().map(SessionError::Rejected),
                Err(err) => Some(err),
            };
            if let Some(err) = refused {
                if handed.is_empty() {
                    self.want.store(wanted, Ordering::Relaxed);
                    return Err(err);
                }
                let parts: Vec<String> = handed
                    .iter()
                    .flat_map(|(_, c)| c.iter().map(|c| view.part_name(*c)))
                    .collect();
                return Err(SessionError::Rejected(CtlError::new(
                    CtlStatus::InvalidRequest,
                    format!(
                        "{err}; {} went back already, and this controller still holds the rest",
                        parts.join(", ")
                    ),
                )));
            }
            self.group().released(&channels);
            self.publishers().retain(|c, _| !channels.contains(c));
            self.taken().retain(|c, _| !channels.contains(c));
            handed.push((holder, channels));
        }
        Ok(handed)
    }
}

impl Controller {
    /// The parts a higher class took from this controller, kept from it
    /// until [`Self::resume`].
    pub fn parked(&self) -> Vec<Parked> {
        self.leases.sync(&self.participant);
        self.leases.parked().clone()
    }

    /// Hands the parked parts back to this controller: the keeper asks for
    /// them again (once their holder lets go, when it still holds them).
    pub fn resume(&self) -> Vec<String> {
        let resumed: Vec<String> = std::mem::take(&mut *self.leases.parked())
            .into_iter()
            .map(|p| p.part)
            .collect();
        if !resumed.is_empty() {
            info!(participant = %self.participant.id(), parts = ?resumed, "resumed");
        }
        self.leases.wake.notify_one();
        resumed
    }

    pub(super) fn report_parked(&self, reported: &mut Vec<String>) {
        let now = self.parked();
        for parked in &now {
            if !reported.contains(&parked.part) {
                push_event(
                    &self.events,
                    RunEvent::Parked {
                        part: parked.part.clone(),
                        by: parked.by.to_string(),
                        message: parked.message(),
                    },
                );
            }
        }
        *reported = now.into_iter().map(|p| p.part).collect();
    }

    /// Gives the leases back to the `to`-class controller they took the parts from,
    /// and stops the keeper from re-requesting them. That controller resumes those
    /// parts as by its own [`Self::resume`], with a [`RunEvent::HandedBack`]; a
    /// plain [`Self::release`] leaves it parked. Waits, up to the wait timeout,
    /// for it to hold them again ([`HandBack::taken`]).
    ///
    /// # Errors
    ///
    /// Refused, with nothing released, when a lease took its part from nobody or
    /// from another class, when the robot is held, or when that controller or the
    /// host does not support `lease.handback`.
    pub async fn release_to(&self, to: PriorityClass) -> Result<Vec<HandBack>, SessionError> {
        let handed = self.leases.hand_back(&self.participant, to).await?;
        let view = self.participant.authority().ok_or(SessionError::Closed)?;
        let waited = self
            .participant
            .wait_for("the parts to be taken back", self.wait_timeout, |view| {
                handed.iter().all(|(holder, channels)| {
                    channels
                        .iter()
                        .all(|c| view.lease(*c).is_some_and(|l| &l.holder == holder))
                })
            })
            .await;
        let taken = waited.is_ok();
        let backs = handed
            .into_iter()
            .map(|(to, channels)| HandBack {
                parts: channels.iter().map(|c| view.part_name(*c)).collect(),
                to,
                taken,
            })
            .collect();
        info!(participant = %self.participant.id(), handed = ?backs, "handed back");
        Ok(backs)
    }
}
