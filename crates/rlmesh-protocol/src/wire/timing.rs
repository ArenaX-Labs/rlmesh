#[allow(unused_imports)]
use crate::prelude::*;

/// An absent field was not measured, so a reader can tell silence from zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EndpointTiming {
    pub total_ns: Option<u64>,
    pub decode_ns: Option<u64>,
    /// User code included.
    pub user_ns: Option<u64>,
    pub encode_ns: Option<u64>,
    /// Before the handler ran: a lock, the authority view.
    pub queue_ns: Option<u64>,
    /// When this one was dispatched.
    pub in_flight: Option<u32>,
    /// Inside `user_ns`.
    pub adapter_ns: Option<u64>,
    pub held_episodes: Option<u32>,
    pub held_state_bytes: Option<u64>,
    /// Straggler skew across a vector env's lanes.
    pub lane_skew_ns: Option<u64>,
    /// Outside the model's lock, inside `user_ns`.
    pub preprocess_ns: Option<u64>,
    /// Inside `queue_ns`: for the preprocess stage, then for the lock.
    pub lock_wait_ns: Option<u64>,
    /// Under the model's lock, inside `user_ns`.
    pub forward_ns: Option<u64>,
    /// The lanes of the call this request rode in.
    pub rows: Option<u32>,
}

/// Zero (unmeasured) is `None`.
pub fn ns(elapsed: core::time::Duration) -> Option<u64> {
    let ns = u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX);
    (ns != 0).then_some(ns)
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::time::Duration;

    #[test]
    fn an_unmeasured_duration_is_none_and_a_huge_one_saturates() {
        assert_eq!(ns(Duration::ZERO), None);
        assert_eq!(ns(Duration::from_micros(5)), Some(5_000));
        assert_eq!(ns(Duration::MAX), Some(u64::MAX));
    }
}
