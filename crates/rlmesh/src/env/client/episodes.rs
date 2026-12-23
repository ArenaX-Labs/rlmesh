use crate::lockstep::Step;
use rlmesh_spaces as spaces;

#[derive(Clone, Debug, Default)]
pub(super) struct Episodes {
    lanes: Vec<Lane>,
    interrupted: Vec<Ended>,
}

#[derive(Clone, Debug, Default)]
enum Lane {
    #[default]
    Idle,
    Active(String),
    Pending {
        same_step: bool,
    },
}

#[derive(Clone, Debug)]
pub(super) struct Ended {
    pub(super) lane: usize,
    pub(super) id: String,
}

impl Episodes {
    pub(super) fn new(num_envs: usize) -> Self {
        Self {
            lanes: (0..num_envs).map(|_| Lane::Idle).collect(),
            interrupted: Vec::new(),
        }
    }

    pub(super) fn reset(&mut self, lanes: &[u32], ids: &[String]) {
        let all: Vec<u32>;
        let lanes = if lanes.is_empty() {
            all = (0..self.lanes.len() as u32).collect();
            &all
        } else {
            lanes
        };
        for (pos, &lane) in lanes.iter().enumerate() {
            let Some(slot) = self.lanes.get_mut(lane as usize) else {
                continue;
            };
            let started = Lane::Active(ids.get(pos).cloned().unwrap_or_default());
            if let Lane::Active(id) = std::mem::replace(slot, started) {
                let lane = lane as usize;
                self.interrupted.push(Ended { lane, id });
            }
        }
    }

    pub(super) fn step(
        &mut self,
        result: &Step,
        ids: &[String],
        mode: spaces::types::AutoresetMode,
    ) -> Vec<Ended> {
        use spaces::types::AutoresetMode;
        let mut completed = std::mem::take(&mut self.interrupted);
        for (lane, slot) in self.lanes.iter_mut().enumerate() {
            let terminated = result.terminated.get(lane).copied().unwrap_or(false);
            let truncated = result.truncated.get(lane).copied().unwrap_or(false);
            let id = || ids.get(lane).cloned().unwrap_or_default();
            let id = match std::mem::take(slot) {
                Lane::Active(id) => id,
                Lane::Pending { same_step: false } => {
                    *slot = Lane::Active(id());
                    continue;
                }
                Lane::Pending { same_step: true } => id(),
                Lane::Idle => continue,
            };
            if terminated || truncated {
                completed.push(Ended { lane, id });
                *slot = match mode {
                    AutoresetMode::NextStep => Lane::Pending { same_step: false },
                    AutoresetMode::SameStep => Lane::Pending { same_step: true },
                    AutoresetMode::Disabled => Lane::Idle,
                };
            } else {
                *slot = Lane::Active(id);
            }
        }
        completed
    }
}
