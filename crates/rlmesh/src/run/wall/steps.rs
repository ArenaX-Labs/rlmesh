//! The steps of a delta a robot was never given: a delta moves the robot by what arrives, so a
//! step lost to a gap between chunks, a late chunk or a slow robot loop is distance lost. They
//! are counted from what the robot itself reports it applied.

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use rlmesh_session::Participant;
use rlmesh_session::sample::{SampleSubscriber, SubscribeOptions};
use rlmesh_session::wire::{EdgeMode, LeaseToken, PartSpec, Sample};

/// Steps under one lease, with no stop between them.
#[derive(Debug)]
struct Stretch {
    token: LeaseToken,
    first_ns: i64,
    last_ns: i64,
    given: u64,
}

/// One delta part's count.
#[derive(Debug, Default)]
struct Count {
    period_ns: i64,
    seq: u64,
    open: Option<Stretch>,
    lost: u64,
}

impl Count {
    /// Counts what the robot applied on one tick; `ours` tells the run's own leases.
    fn on(&mut self, sample: &Sample, ours: impl Fn(LeaseToken) -> bool) {
        // Past a report that was lost nothing is known.
        if sample.seq != self.seq + 1 {
            self.close();
        }
        self.seq = sample.seq;
        let Some(applied) = sample.applied else {
            return;
        };
        if !applied.present {
            if matches!(
                applied.mode,
                EdgeMode::Safe | EdgeMode::Estop | EdgeMode::Idle
            ) {
                self.close();
            }
            return;
        }
        let (token, now_ns) = (applied.lease_token, sample.capture_ns);
        match &mut self.open {
            Some(open) if open.token == token => {
                open.last_ns = now_ns;
                open.given += 1;
            }
            _ => {
                self.close();
                self.open = ours(token).then_some(Stretch {
                    token,
                    first_ns: now_ns,
                    last_ns: now_ns,
                    given: 1,
                });
            }
        }
    }

    fn close(&mut self) {
        if let Some(open) = self.open.take() {
            let span = (open.last_ns - open.first_ns) as f64 / self.period_ns as f64;
            self.lost += (span.round() as u64 + 1).saturating_sub(open.given);
        }
    }
}

/// The count of every delta part a run commands.
pub(super) struct Steps {
    counts: Vec<Arc<Mutex<Count>>>,
    _reports: Vec<SampleSubscriber>,
}

impl Steps {
    /// Follows what `commanded`'s delta parts apply at `tick_hz`: `None` when there are none, or
    /// the robot does not let the run read it.
    pub(super) async fn follow(
        participant: &Arc<Participant>,
        commanded: &[PartSpec],
        tick_hz: f64,
    ) -> Option<Self> {
        let deltas = commanded.iter().filter(|part| {
            part.command
                .as_ref()
                .is_some_and(|command| command.is_delta())
        });
        let (mut counts, mut reports) = (Vec::new(), Vec::new());
        for part in deltas {
            let count = Arc::new(Mutex::new(Count {
                period_ns: Duration::from_secs_f64(1.0 / tick_hz).as_nanos().max(1) as i64,
                ..Count::default()
            }));
            let (counted, me) = (Arc::clone(&count), Arc::downgrade(participant));
            let known = Mutex::new(BTreeSet::new());
            let ours = move |token: LeaseToken| {
                let mut known = known.lock().unwrap_or_else(PoisonError::into_inner);
                if let Some(me) = me.upgrade() {
                    let leases = me.authority().map(|view| view.leases).unwrap_or_default();
                    let mine = leases.into_iter().filter(|lease| lease.holder == *me.id());
                    known.extend(mine.map(|lease| lease.token.0));
                }
                known.contains(&token.0)
            };
            let options = SubscribeOptions {
                on_sample: Some(Arc::new(move |received| {
                    let mut count = counted.lock().unwrap_or_else(PoisonError::into_inner);
                    count.on(&received.sample, &ours);
                })),
                ..SubscribeOptions::default()
            };
            let followed = participant
                .subscribe_applied(&part.owner, part.path.as_str(), options)
                .await;
            match followed {
                Ok(report) => reports.push(report),
                Err(err) => {
                    tracing::warn!(part = %part.path, %err, "the run cannot count lost steps");
                    return None;
                }
            }
            counts.push(count);
        }
        (!counts.is_empty()).then_some(Self {
            counts,
            _reports: reports,
        })
    }

    pub(super) fn lost(&self) -> u64 {
        let lost = self.counts.iter().map(|count| {
            let mut count = count.lock().unwrap_or_else(PoisonError::into_inner);
            count.close();
            count.lost
        });
        lost.sum()
    }
}

#[cfg(test)]
mod tests {
    use rlmesh_session::wire::{Applied, ChannelId, Epoch};

    use super::*;

    const MS: i64 = 1_000_000;

    /// What a robot reports each `every` ms, given a step of a 50 ms grid on each of `slots`.
    fn reported(slots: &[i64], mode: EdgeMode, token: u64) -> Vec<Sample> {
        let last = slots.iter().max().unwrap() + 1;
        let ticks = (0..last * 5).map(|tick| {
            let given = tick % 5 == 0 && slots.contains(&(tick / 5));
            Sample {
                channel: ChannelId(2),
                epoch: Epoch(1),
                seq: tick as u64 + 1,
                capture_ns: tick * 10 * MS,
                publish_ns: 0,
                tick: 0,
                payload: bytes::Bytes::new(),
                applied: Some(Applied {
                    present: given,
                    lease_token: LeaseToken(token),
                    ..Applied::absent(if given { EdgeMode::Driving } else { mode })
                }),
            }
        });
        ticks.collect()
    }

    fn lost(samples: &[Sample]) -> u64 {
        let mut count = Count {
            period_ns: 50 * MS,
            ..Count::default()
        };
        samples
            .iter()
            .for_each(|s| count.on(s, |token| token.0 == 1));
        count.close();
        count.lost
    }

    #[test]
    fn a_step_between_two_the_robot_was_given_is_lost_unless_it_stopped_or_was_another_s() {
        let driving = EdgeMode::Driving;
        assert_eq!(lost(&reported(&[0, 1, 2, 3], driving, 1)), 0);
        assert_eq!(lost(&reported(&[0, 1, 4, 5, 7], driving, 1)), 3);
        assert_eq!(lost(&reported(&[0, 1, 4, 5], EdgeMode::Safe, 1)), 0);
        assert_eq!(lost(&reported(&[0, 1, 4, 5], driving, 2)), 0);
        let mut gap = reported(&[0, 1, 4, 5], driving, 1);
        gap.remove(12);
        assert_eq!(lost(&gap), 0, "a lost report says nothing of the steps");
    }

    #[test]
    fn a_robot_that_loops_slower_than_the_model_acts_loses_the_steps_it_skips() {
        let every_125_ms = (0..9).map(|i| {
            let mut sample = reported(&[0], EdgeMode::Driving, 1).remove(0);
            sample.seq = i as u64 + 1;
            sample.capture_ns = i * 125 * MS;
            sample
        });
        assert_eq!(
            lost(&every_125_ms.collect::<Vec<_>>()),
            12,
            "21 steps in a second"
        );
    }
}
