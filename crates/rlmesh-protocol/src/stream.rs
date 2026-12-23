#[allow(unused_imports)]
use crate::prelude::*;

use core::time::Duration;

use crate::wire::{Epoch, Sample, StreamSpec};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SampleStats {
    pub received: u64,
    pub lost: u64,
    /// Reordered, duplicated, or already served from history.
    pub out_of_order: u64,
    pub stale_epoch: u64,
    pub undecodable: u64,
    /// The wrong layout or channel.
    pub malformed: u64,
    pub stale_reads: u64,
    pub from_history: u64,
    pub last_seq: u64,
}

impl SampleStats {
    pub fn accept(
        &mut self,
        seq: u64,
        epoch: Epoch,
        view_epoch: Epoch,
        from_history: bool,
    ) -> bool {
        if epoch < view_epoch {
            self.stale_epoch += 1;
            false
        } else if self.last_seq > 0 && seq <= self.last_seq {
            self.out_of_order += 1;
            false
        } else {
            if self.last_seq > 0 {
                self.lost += seq - self.last_seq - 1;
            }
            self.last_seq = seq;
            self.received += 1;
            if from_history {
                self.from_history += 1;
            }
            true
        }
    }
}

/// O(fields), before any view of the value.
pub fn check_sample(spec: &StreamSpec, sample: &Sample) -> Result<(), String> {
    if sample.channel != spec.channel {
        return Err(format!("{} on {}'s key", sample.channel, spec.channel));
    }
    match (spec.applied, sample.applied) {
        (true, Some(a)) if !a.present => {
            if sample.payload.is_empty() {
                Ok(())
            } else {
                Err("an absent applied value with a payload".into())
            }
        }
        (true, None) => Err("an applied sample without metadata".into()),
        _ => spec.check_payload(&sample.payload),
    }
}

/// Never, without a `max_age`.
pub fn is_stale(age_ns: i64, max_age: Option<Duration>) -> bool {
    max_age.is_some_and(|max| u128::try_from(age_ns).is_ok_and(|age| age > max.as_nanos()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gaps_are_losses_and_old_or_repeated_seqs_are_dropped() {
        let mut stats = SampleStats::default();
        assert!(stats.accept(1, Epoch(1), Epoch(1), false));
        assert!(stats.accept(2, Epoch(1), Epoch(1), true));
        assert!(stats.accept(5, Epoch(1), Epoch(1), false));
        assert!(!stats.accept(5, Epoch(1), Epoch(1), false));
        assert!(!stats.accept(3, Epoch(1), Epoch(1), false));
        assert!(!stats.accept(9, Epoch(1), Epoch(2), false));
        assert_eq!(
            stats,
            SampleStats {
                received: 3,
                lost: 2,
                out_of_order: 2,
                stale_epoch: 1,
                from_history: 1,
                last_seq: 5,
                ..SampleStats::default()
            }
        );
    }

    #[test]
    fn staleness_needs_a_bound_and_a_non_negative_age() {
        let bound = Some(Duration::from_millis(10));
        assert!(!is_stale(10_000_000, bound));
        assert!(is_stale(10_000_001, bound));
        assert!(!is_stale(-1, bound));
        assert!(!is_stale(i64::MAX, None));
    }
}
