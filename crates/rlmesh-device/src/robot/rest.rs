use alloc::sync::Arc;
use alloc::vec::Vec;

use rlmesh_protocol::edge::EdgeTick;
use rlmesh_protocol::wire::{EdgeMode, ReasonCode};

use super::{Robot, Tick};
use crate::map::Authored;

/// What a part answers while it has no edge, which a robot out of its session never has.
pub(super) struct Rest {
    safe: Option<Arc<str>>,
    /// The member of its group that an earlier edge drove last.
    driven: Option<usize>,
    /// A local e-stop the session has not been disarmed and armed past.
    pub(super) stopped: Option<ReasonCode>,
}

pub(super) fn of(parts: &[Authored]) -> Vec<Rest> {
    let safe = |part: &Authored| {
        part.commanded
            .then_some(part.safe.as_deref())
            .flatten()
            .map(Arc::from)
    };
    parts
        .iter()
        .map(|part| Rest {
            safe: safe(part),
            driven: None,
            stopped: None,
        })
        .collect()
}

impl Robot {
    /// A part it drove answers its safe behaviour from now on. [`Self::poll`] joins again.
    pub fn leave(&mut self) {
        self.restart();
    }

    /// Takes over the motors of `before`: what that one drove stops here first, and its e-stop
    /// stays latched. Call it after `before` left and before this robot's first [`Self::poll`].
    pub fn follow(&mut self, before: &Robot) {
        for (path, rest) in self.paths.iter().zip(&mut self.rest) {
            let Some(was) = before.part(path) else {
                continue;
            };
            let drove = before.driven(was).and_then(|part| before.paths.get(part));
            rest.driven = drove.and_then(|drove| self.paths.iter().position(|p| p == drove));
            rest.stopped = before.rest.get(was).and_then(|r| r.stopped);
        }
        if let Some(reason) = &before.estop {
            self.latch(reason.clone());
        }
    }

    pub(crate) fn longest_safe(&self) -> usize {
        let names = self.rest.iter().filter_map(|r| r.safe.as_ref());
        names.map(|s| s.len()).max().unwrap_or(0)
    }

    pub(super) fn driven(&self, part: usize) -> Option<usize> {
        let edge = self.edge_of.get(part).copied().flatten();
        edge.and_then(|index| self.edges.get(index)?.core.driven())
            .and_then(|channel| self.part_of(channel))
            .or_else(|| self.rest.get(part)?.driven)
    }

    /// Keeps what each group drove, and the e-stop it is behind, before its edge goes.
    pub(super) fn keep_driven(&mut self) {
        self.see_latch();
        for part in 0..self.rest.len() {
            let driven = self.driven(part);
            let edge = self.edge_of.get(part).copied().flatten();
            let edge = edge.and_then(|index| self.edges.get(index));
            let stopped = edge.map(|e| e.core.stopped());
            if let Some(rest) = self.rest.get_mut(part) {
                rest.driven = driven;
                rest.stopped = stopped.unwrap_or(rest.stopped);
            }
        }
    }

    /// `None` for a part that takes no commands or has applied none.
    pub(super) fn at_rest(&self, part: usize) -> Option<Tick> {
        let safe = self.rest.get(part)?.safe.clone()?;
        let driven = self.driven(part);
        let latched = self.estop.is_some();
        (latched || driven.is_some()).then(|| Tick {
            tick: EdgeTick {
                mode: if latched {
                    EdgeMode::Estop
                } else {
                    EdgeMode::Safe
                },
                channel: None,
                action: None,
                safe_behavior: Some(safe),
                report: None,
                handover: None,
                applied: Vec::new(),
            },
            part: driven.or(Some(part)),
        })
    }
}

#[cfg(test)]
mod tests;
