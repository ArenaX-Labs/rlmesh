//! What a robot makes of the chunks a run sends it, as it reports to its session's host: how many
//! it took, and how many it refused and why. A robot that refuses every one stands still, and
//! nothing on the run's own side shows it.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use rlmesh_session::sdk::rejection_name;
use rlmesh_session::wire::{HostHealth, ParticipantId};
use rlmesh_session::{HealthSubscription, Participant};
use tokio::sync::Notify;

/// Longer than the host's reports are apart.
const REPORT: Duration = Duration::from_millis(2500);

/// A robot's counts since it joined its session.
#[derive(Clone, Debug, Default, PartialEq)]
struct Counts {
    took: u64,
    refused: BTreeMap<String, u64>,
}

impl Counts {
    fn total(&self) -> u64 {
        self.took + self.refused.values().sum::<u64>()
    }
}

#[derive(Default)]
struct Seen {
    /// The robot's counts before the run sent it anything.
    before: Option<Counts>,
    now: Counts,
    /// The first report came after the run's first chunk and may count some of them.
    late: bool,
    reports: u64,
    said: bool,
}

impl Seen {
    /// What the robot took and refused of the run's.
    fn since(&self) -> Counts {
        let before = self.before.clone().unwrap_or_default();
        let refused = self.now.refused.iter().filter_map(|(why, n)| {
            let new = n.saturating_sub(before.refused.get(why).copied().unwrap_or(0));
            (new > 0).then(|| (why.clone(), new))
        });
        Counts {
            took: self.now.took.saturating_sub(before.took),
            refused: refused.collect(),
        }
    }

    /// Takes in a report made when at most `sent` chunks were out, and gives what to say of the
    /// first refusal.
    fn on(&mut self, counts: Counts, sent: u64) -> Option<String> {
        let all_ours = sent > 0 && counts.total() <= sent;
        if self.before.is_none() {
            self.late = sent > 0 && !all_ours;
            self.before = Some(match all_ours {
                true => Counts::default(),
                false => counts.clone(),
            });
        }
        self.now = counts;
        self.reports += 1;
        let refused = self.since().refused;
        if self.said || refused.is_empty() {
            return None;
        }
        self.said = true;
        Some(words(&refused))
    }
}

/// `refused` in words: how many, and why.
pub(super) fn words(refused: &BTreeMap<String, u64>) -> String {
    let each = refused.iter().map(|(why, n)| {
        let means = match why.as_str() {
            "invalid_value" => " (a value that is not finite, or no rotation)",
            "too_old" | "expired" => " (it came later than the part's max_action_age_ms allows)",
            "clock_uncertain" | "no_clock_mapping" => {
                " (the two computers' clocks are not matched closely enough)"
            }
            "malformed" => " (not of the part's size)",
            _ => "",
        };
        format!("{n} {why}{means}")
    });
    each.collect::<Vec<_>>().join(", ")
}

/// Follows a robot's reports for one run.
pub(super) struct Taken {
    seen: Arc<Mutex<Seen>>,
    /// The most chunks the run can have sent so far.
    sent: Arc<AtomicU64>,
    reported: Arc<Notify>,
    _reports: HealthSubscription,
}

impl Taken {
    /// Starts following `robot`. `None` when the session gives no reports.
    pub(super) async fn follow(participant: &Participant, robot: &ParticipantId) -> Option<Self> {
        let seen: Arc<Mutex<Seen>> = Arc::default();
        let (reported, sent) = (Arc::new(Notify::new()), Arc::new(AtomicU64::new(0)));
        let (into, tell, of) = (Arc::clone(&seen), Arc::clone(&reported), robot.clone());
        let out = Arc::clone(&sent);
        let on_health = move |health: HostHealth| {
            let Some(link) = health.link(&of) else {
                return;
            };
            let refused = link.rejected.iter().filter(|(_, n)| *n > 0);
            let counts = Counts {
                took: link.chunks_accepted,
                refused: refused.map(|(why, n)| (rejection_name(*why), *n)).collect(),
            };
            let first = lock(&into).on(counts, out.load(Ordering::Relaxed));
            if let Some(why) = first {
                tracing::warn!(robot = %of, "robot {of} refuses chunks of this run: {why}");
            }
            tell.notify_waiters();
        };
        match participant.host_health(on_health).await {
            Ok(reports) => Some(Self {
                seen,
                sent,
                reported,
                _reports: reports,
            }),
            Err(err) => {
                tracing::warn!(%robot, %err, "the run cannot count what its robot refuses");
                None
            }
        }
    }

    pub(super) fn sent(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.sent)
    }

    /// What the robot took of the run's chunks, and refused by reason: at once when it took some
    /// and refused none, else once the last chunk is reported. `None` when that is not known.
    pub(super) async fn end(&self) -> Option<(u64, BTreeMap<String, u64>)> {
        let asked = lock(&self.seen).reports;
        loop {
            let reported = self.reported.notified();
            let (counts, reports, late) = {
                let seen = lock(&self.seen);
                (seen.since(), seen.reports, seen.late)
            };
            let any = counts.took > 0 || !counts.refused.is_empty();
            let fine = counts.took > 0 && counts.refused.is_empty();
            // The report under way may be from before the last chunk.
            if fine || reports >= asked + 2 {
                return (any || !late).then_some((counts.took, counts.refused));
            }
            if tokio::time::timeout(REPORT, reported).await.is_err() {
                return any.then_some((counts.took, counts.refused));
            }
        }
    }
}

fn lock(seen: &Mutex<Seen>) -> MutexGuard<'_, Seen> {
    seen.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts(took: u64, invalid: u64) -> Counts {
        let refused = [("invalid_value".to_string(), invalid)];
        Counts {
            took,
            refused: refused.into_iter().filter(|(_, n)| *n > 0).collect(),
        }
    }

    #[test]
    fn only_what_the_robot_refused_since_the_run_began_counts_and_the_first_is_said_once() {
        let mut seen = Seen::default();
        assert_eq!(seen.on(counts(7, 2), 0), None, "another run's");
        assert_eq!(seen.since(), counts(0, 0));
        assert_eq!(seen.on(counts(9, 2), 2), None);
        let said = seen.on(counts(9, 5), 5).expect("said at once");
        assert!(said.starts_with("3 invalid_value (") && said.contains("no rotation"));
        assert_eq!(seen.on(counts(9, 6), 6), None, "said once");
        assert_eq!(seen.since(), counts(2, 4));

        let mut late = Seen::default();
        assert!(
            late.on(counts(0, 3), 4).is_some(),
            "all of them can only be this run's"
        );
        assert_eq!(late.since(), counts(0, 3));
        let mut mixed = Seen::default();
        assert_eq!(mixed.on(counts(50, 3), 4), None, "some are another run's");
        assert!(mixed.late && !late.late && !seen.late);
    }
}
