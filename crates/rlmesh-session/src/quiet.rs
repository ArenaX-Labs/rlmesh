use std::collections::HashMap;
use std::time::Duration;

use crate::clock::elapsed;

pub(crate) const QUIET: Duration = Duration::from_secs(10);

#[derive(Debug, Default)]
pub(crate) struct Quiet {
    last: HashMap<(&'static str, String), (i64, u64)>,
}

impl Quiet {
    pub(crate) fn admit(&mut self, what: &'static str, subject: &str, now_ns: i64) -> Option<u64> {
        if self.last.len() > 256 {
            self.last.retain(|_, (at, _)| elapsed(now_ns, *at) < QUIET);
        }
        match self.last.get_mut(&(what, subject.to_owned())) {
            Some((at, held)) if elapsed(now_ns, *at) < QUIET => {
                *held += 1;
                None
            }
            Some((at, held)) => {
                *at = now_ns;
                Some(std::mem::take(held))
            }
            None => {
                self.last.insert((what, subject.to_owned()), (now_ns, 0));
                Some(0)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::nanos;

    #[test]
    fn a_warning_repeats_once_per_quiet_period_and_says_how_many_it_held_back() {
        let mut quiet = Quiet::default();
        let start = 7_000_000_000;
        let quiet_ns = nanos(QUIET);
        assert_eq!(quiet.admit("dropped", "eyes", start), Some(0));
        assert_eq!(quiet.admit("dropped", "eyes", start), None);
        assert_eq!(quiet.admit("dropped", "eyes", start + quiet_ns / 2), None);
        assert_eq!(quiet.admit("dropped", "cam", start), Some(0));
        assert_eq!(quiet.admit("held", "eyes", start), Some(0));
        assert_eq!(quiet.admit("dropped", "eyes", start + quiet_ns - 1), None);
        assert_eq!(quiet.admit("dropped", "eyes", start + quiet_ns), Some(3));
        assert_eq!(
            quiet.admit("dropped", "eyes", start + quiet_ns * 3),
            Some(0)
        );
    }

    #[test]
    fn a_crowded_throttle_forgets_subjects_quiet_for_a_period() {
        let mut quiet = Quiet::default();
        for subject in 0..=256 {
            assert_eq!(quiet.admit("dropped", &subject.to_string(), 0), Some(0));
        }
        let later = nanos(QUIET);
        assert_eq!(quiet.admit("dropped", "late", later), Some(0));
        assert_eq!(quiet.last.len(), 1);
        assert_eq!(quiet.admit("dropped", "0", later), Some(0));
    }
}
