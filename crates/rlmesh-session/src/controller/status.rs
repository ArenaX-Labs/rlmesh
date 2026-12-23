use std::collections::VecDeque;
use std::sync::Mutex;

use crate::wire::{ChannelId, Mode, ParticipantId, Reason};
use tracing::warn;

use crate::schedule::RunEvent;

use super::Controller;

const EVENTS: usize = 256;

impl Controller {
    /// Each robot this controller commands that is held, with why it takes
    /// no lease and how to re-arm it, by the authority state: no request to
    /// the host.
    pub fn held_refusals(&self) -> Vec<(ParticipantId, String)> {
        let channels = self.binding().channels();
        self.participant.authority_view().with(|view| {
            let Some(view) = view else {
                return Vec::new();
            };
            let mut robots: Vec<&ParticipantId> = channels
                .iter()
                .filter_map(|channel| view.part(*channel))
                .map(|part| &part.owner)
                .collect();
            robots.sort();
            robots.dedup();
            robots
                .into_iter()
                .filter_map(|robot| Some((robot.clone(), view.held_refusal(robot)?)))
                .collect()
        })
    }

    /// What this controller waits for before it can command, when the
    /// session is not armed: its mode in words. `None` while armed or
    /// active, and for a controller that commands nothing.
    pub fn waiting(&self) -> Option<String> {
        if self.binding().channels().is_empty() {
            return None;
        }
        let mode = self
            .participant
            .authority_view()
            .with(|v| v.map(|v| v.mode))?;
        let arm = "robot.arm()";
        match mode {
            Mode::Armed | Mode::Active => None,
            Mode::Disarmed => Some(format!(
                "the session is DISARMED: this controller commands nothing until it is armed ({arm})"
            )),
            Mode::Safe => Some(format!(
                "the session is SAFE: this controller commands nothing until it is armed again ({arm})"
            )),
            Mode::Estop => Some(
                "the session is in ESTOP: this controller commands nothing until the e-stop is \
                 cleared and the session disarmed and armed again"
                    .into(),
            ),
        }
    }

    pub(super) fn report_waiting(&self, reported: &mut Option<String>) {
        let now = self.waiting();
        if let Some(message) = &now
            && reported.as_ref() != Some(message)
        {
            push_event(
                &self.events,
                RunEvent::WaitingToArm {
                    message: message.clone(),
                },
            );
        }
        *reported = now;
    }

    pub(super) fn report_held(&self, reported: &mut Vec<ParticipantId>) {
        let now = self.held_refusals();
        for (robot, message) in &now {
            if !reported.contains(robot) {
                warn!(participant = %self.participant.id(), "{message}");
                push_event(
                    &self.events,
                    RunEvent::RobotHeld {
                        message: message.clone(),
                    },
                );
            }
        }
        *reported = now.into_iter().map(|(robot, _)| robot).collect();
    }

    /// Each leased part whose edge refuses this controller's chunks for its
    /// clock, by the authority state: the part and the refusal in words.
    pub fn clock_refusals(&self) -> Vec<(ChannelId, String)> {
        let leases = self.leases();
        let me = self.participant.id();
        self.participant.authority_view().with(|view| {
            let Some(view) = view else {
                return Vec::new();
            };
            leases
                .iter()
                .filter_map(|lease| {
                    let refusal = view.clock_refusal(lease.channel, me)?;
                    let part = view.part(lease.channel)?;
                    Some((
                        lease.channel,
                        refusal.explain(&part.owner, part.path.as_str()),
                    ))
                })
                .collect()
        })
    }

    pub(super) fn report_clock_refusals(&self, refused: &mut Vec<ChannelId>) {
        let now = self.clock_refusals();
        for (channel, message) in &now {
            if !refused.contains(channel) {
                warn!(participant = %self.participant.id(), "{message}");
                push_event(
                    &self.events,
                    RunEvent::ClockRefused {
                        message: message.clone(),
                    },
                );
            }
        }
        *refused = now.into_iter().map(|(channel, _)| channel).collect();
    }

    /// Why the session is gone for this controller: the host, or its
    /// robot's roster entry left absent.
    pub fn lost(&self) -> Option<Reason> {
        self.participant.host_lost().or_else(|| {
            self.participant.authority_view().with(|view| {
                let robot = view?.participant(&self.binding().robot)?;
                (!robot.present).then(|| robot.left.clone().unwrap_or_default())
            })
        })
    }

    /// Takes the events reported so far (`rate_drift`, inference pending),
    /// oldest first.
    pub fn drain_events(&self) -> Vec<RunEvent> {
        self.events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .drain(..)
            .collect()
    }
}

pub(super) fn push_event(events: &Mutex<VecDeque<RunEvent>>, event: RunEvent) {
    warn!(%event, "controller");
    let mut events = events
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if events.len() == EVENTS {
        events.pop_front();
    }
    events.push_back(event);
}
