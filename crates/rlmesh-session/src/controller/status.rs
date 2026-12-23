use std::collections::VecDeque;
use std::sync::Mutex;

use crate::wire::{ChannelId, Mode, PartSpec, ParticipantId, Reason, ReasonCode};
use tracing::warn;

use crate::cache::Skip;
use crate::schedule::RunEvent;
use crate::spec::Binding;

use super::Controller;

const EVENTS: usize = 256;

impl Controller {
    /// Each robot this controller commands that is held, with why it takes
    /// no lease and how to re-arm it, by the authority state: no request to
    /// the host.
    pub fn held_refusals(&self) -> Vec<(ParticipantId, String)> {
        let binding = self.binding();
        let channels = binding.channels();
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
                .filter_map(|robot| {
                    let code = view.held.iter().find(|h| h.robot == *robot)?.reason.code;
                    let why = view.held_refusal(robot)? + starved(&binding, code);
                    Some((robot.clone(), why))
                })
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
        let view = self.participant.authority_view();
        let (mode, estop) = view.with(|v| v.map(|v| (v.mode, v.estop_refusal())))?;
        let arm = "robot.arm()";
        match mode {
            Mode::Armed | Mode::Active => None,
            Mode::Disarmed => Some(format!(
                "the session is DISARMED: this controller commands nothing until it is armed ({arm})"
            )),
            Mode::Safe => Some(format!(
                "the session is SAFE: this controller commands nothing until it is armed again ({arm})"
            )),
            Mode::Estop => Some(match estop {
                Some(who) => {
                    format!("the session is in ESTOP and this controller commands nothing: {who}")
                }
                None => "the session is in ESTOP: this controller commands nothing until the \
                         session is disarmed and armed again"
                    .into(),
            }),
        }
    }

    /// What a run that is not predicting waits for: the inputs `skip` names, and unless it runs
    /// in shadow, what keeps the leases from it. `None` when nothing does.
    pub(super) fn waits_for(&self, skip: Option<&Skip>, shadow: bool) -> Option<String> {
        let binding = self.binding();
        let mut waits = Vec::new();
        if let Some(skip) = skip {
            let gone = self.rebinder.sources();
            let mut each = |entries: &[String], what: &str| {
                for entry in entries {
                    let part = binding.inputs.iter().find(|r| r.entry == *entry);
                    let part = part.and_then(|r| r.part.as_ref());
                    let part = part.map_or_else(|| entry.clone(), PartSpec::qualified);
                    let left = gone.gone.iter().any(|g| g.entry == *entry);
                    waits.push(match left {
                        true => format!("the publisher of {part} left the session"),
                        false => format!("{part} {what}"),
                    });
                }
            };
            each(&skip.waiting, "has sent no sample yet");
            each(&skip.stale, "has sent no sample recent enough");
            each(&skip.gaps, "lost samples of its window");
        }
        if !shadow {
            waits.extend(self.unleased(&binding.channels()));
        }
        (!waits.is_empty()).then(|| waits.join("; "))
    }

    /// Why this controller does not hold its leases on `channels`.
    fn unleased(&self, channels: &[ChannelId]) -> Vec<String> {
        if channels.is_empty() || self.holds() {
            return Vec::new();
        }
        let mut why: Vec<String> = self.waiting().into_iter().collect();
        why.extend(self.held_refusals().into_iter().map(|(_, message)| message));
        let parked = self.parked();
        let me = self.participant.id();
        self.participant.authority_view().with(|view| {
            why.extend(parked.iter().map(|part| part.waits(view)));
            for lease in view.iter().flat_map(|view| &view.leases) {
                let part = view.map(|v| v.part_name(lease.channel)).unwrap_or_default();
                if &lease.holder != me
                    && channels.contains(&lease.channel)
                    && !parked.iter().any(|p| p.part == part)
                {
                    why.push(format!(
                        "{part} is held by {} ({})",
                        lease.holder, lease.priority
                    ));
                }
            }
        });
        if why.is_empty() {
            why.push("its leases are not granted yet".into());
        }
        why
    }

    /// `reported` is the mode it last said this for, and whether an e-stop was latched: the
    /// message itself counts the time since.
    pub(super) fn report_waiting(&self, reported: &mut Option<(Mode, bool)>) {
        let view = self.participant.authority_view();
        let now = view.with(|v| v.map(|v| (v.mode, v.estop_latched)));
        let message = self.waiting();
        let waits = message.is_some();
        if let Some(message) = message.filter(|_| *reported != now) {
            push_event(&self.events, RunEvent::WaitingToArm { message });
        }
        *reported = now.filter(|_| waits);
    }

    pub(super) fn report_held(&self, reported: &mut Vec<ParticipantId>) {
        let now = self.held_refusals();
        for (robot, message) in &now {
            if !reported.contains(robot) {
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

    /// Why the session is gone for this controller: the host is, the host
    /// dropped it, or its robot's roster entry is left absent.
    pub fn lost(&self) -> Option<Reason> {
        self.participant.host_lost().or_else(|| {
            self.participant.authority_view().with(|view| {
                let view = view?;
                if view.participant(self.participant.id()).is_none() {
                    return Some(Reason::new(ReasonCode::HolderLost));
                }
                let robot = view.participant(&self.binding().robot)?;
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

/// What to add for a robot held for `code`, when it ran dry because `binding` gives it one delta
/// at a time.
fn starved(binding: &Binding, code: ReasonCode) -> &'static str {
    let one_delta = binding.actions.iter().any(|row| {
        let command = row.part.as_ref().and_then(|part| part.command.as_ref());
        row.chunk == 1 && command.is_some_and(|command| command.is_delta())
    });
    match one_delta && code == ReasonCode::QueueDry {
        true => {
            "; the model answers one delta at a time, so the robot has none while the model \
             predicts: have it answer several at once"
        }
        false => "",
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::{ControllerSpec, RunOptions, bind, normalise};
    use crate::wire::version::SPEC_VERSION;

    fn binding(command: &str, chunk: u32) -> Binding {
        let robot = ParticipantId::new("arm").expect("id");
        let parts = format!(
            r#"{{"tcp": {{"kind": "pose", "frame": "base", "child": "tool", "hz": 100,
                         "command": "{command}", "safe": "stop"}}}}"#
        );
        let spec = format!(
            r#"{{"hz": 20, "allow": ["rotation"], "actions": {{"tcp": {{"kind": "pose", "at": "tcp", "hz": 20,
                "command": "{command}", "rotation": "quat_xyzw", "chunk": {chunk}}}}}}}"#
        );
        bind(
            &ControllerSpec::parse(&spec).expect("spec"),
            &normalise(&robot, SPEC_VERSION, &parts).expect("parts"),
            &RunOptions::named("model").robot("arm").expect("robot"),
        )
        .expect("bound")
    }

    #[test]
    fn a_robot_that_ran_dry_on_one_delta_at_a_time_says_to_answer_several() {
        let said = starved(&binding("delta", 1), ReasonCode::QueueDry);
        assert!(said.contains("one delta at a time"), "{said}");
        assert!(said.ends_with("have it answer several at once"), "{said}");
        for (binding, code) in [
            (binding("delta", 1), ReasonCode::DeviceWatchdog),
            (binding("delta", 4), ReasonCode::QueueDry),
            (binding("absolute", 1), ReasonCode::QueueDry),
        ] {
            assert_eq!(starved(&binding, code), "");
        }
    }
}
