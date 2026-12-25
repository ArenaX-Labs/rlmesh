//! Robots that are gone with parts that nobody knows to be safe, and what of a session outlives
//! it.

use super::Authority;
use crate::prelude::*;
use crate::wire::{LeftRobot, Mode, ParticipantId, Reason};

/// What a session that ended leaves to the next of its name: only a person takes these back.
#[derive(Clone, Debug, Default)]
pub struct Kept {
    estop: Option<Estop>,
    left: Vec<LeftRobot>,
}

#[derive(Clone, Debug)]
struct Estop {
    latched: bool,
    by: Option<(ParticipantId, Option<String>)>,
    why: Reason,
}

impl Kept {
    /// Whether there is nothing to keep.
    pub fn is_empty(&self) -> bool {
        self.estop.is_none() && self.left.is_empty()
    }
}

impl Authority {
    /// Goes on from what the session of this name before it left ([`Self::close`]).
    pub fn resume(&mut self, kept: Kept) {
        self.left = kept.left;
        if let Some(estop) = kept.estop {
            self.mode = Mode::Estop;
            self.estop_latched = estop.latched;
            self.estop_by = estop.by;
            self.mode_reason = Reason {
                revision: self.revision,
                ..estop.why
            };
        }
    }

    /// The session ends at `now_ns`: its e-stop, and every robot that may still move, those that
    /// are still in it included.
    pub fn close(mut self, now_ns: i64) -> Kept {
        self.now_ns = now_ns;
        let robots: Vec<ParticipantId> = self.roster.keys().cloned().collect();
        for robot in robots {
            self.vanishes(&robot);
        }
        Kept {
            estop: (self.mode == Mode::Estop).then_some(Estop {
                latched: self.estop_latched,
                by: self.estop_by,
                why: self.mode_reason,
            }),
            left: self.left,
        }
    }

    /// `robot` is gone without a word: any part that someone could command may still move.
    pub(super) fn vanishes(&mut self, robot: &ParticipantId) {
        let commanded = self
            .parts
            .values()
            .filter(|p| &p.owner == robot && self.commanded.contains(&p.channel));
        let (channels, paths): (Vec<_>, Vec<_>) =
            commanded.map(|p| (p.channel, p.path.to_string())).unzip();
        self.leaves(robot, paths, &[]);
        for channel in channels {
            self.commanded.remove(&channel);
        }
    }

    /// `robot` leaves with its parts `moving`, which count if someone could command them, and has
    /// made `safe` safe.
    pub(super) fn leaves(&mut self, robot: &ParticipantId, moving: Vec<String>, safe: &[String]) {
        let Some(here) = self.roster.get(robot) else {
            return;
        };
        let known = |l: &LeftRobot| &l.robot == robot && l.device == here.device;
        let mut left = match self.left.iter().position(known) {
            Some(at) => self.left.swap_remove(at),
            None => LeftRobot {
                robot: robot.clone(),
                device: here.device.clone(),
                parts: Vec::new(),
                at_ns: 0,
            },
        };
        let commanded = |path: &String| {
            let mut parts = self.commanded.iter().filter_map(|c| self.parts.get(c));
            parts.any(|p| &p.owner == robot && p.path.as_str() == path)
        };
        left.parts.extend(moving.into_iter().filter(commanded));
        left.parts.sort();
        left.parts.dedup();
        left.parts.retain(|part| !safe.contains(part));
        left.at_ns = self.now_ns;
        if !left.parts.is_empty() {
            self.left.push(left);
        }
    }
}
