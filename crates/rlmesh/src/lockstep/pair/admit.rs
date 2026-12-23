//! The order an env's calls run in. Calls take a ticket in the order they arrive; a whole-env
//! call runs alone, once every call before it has finished, and a lane-scoped call runs beside
//! the lane-scoped calls before it on other lanes, once every whole-env call before it and
//! every earlier call on one of its lanes has finished. A call never runs beside an earlier call
//! of another connection, so a connection that replaces another waits for the env work the old
//! one left running.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};

use tokio::sync::Notify;

#[derive(Clone, Copy)]
struct Entry {
    whole: bool,
    generation: u32,
}

#[derive(Default)]
struct State {
    next: u64,
    unfinished: BTreeMap<u64, Entry>,
    /// The lanes of each unfinished lane-scoped call, kept apart so a whole call's entry stays
    /// small.
    lanes: BTreeMap<u64, Box<[u32]>>,
}

impl State {
    fn beside(&self, at: u64, me: Entry, before_at: u64, before: Entry) -> bool {
        if me.whole || before.whole || before.generation != me.generation {
            return false;
        }
        match (self.lanes.get(&at), self.lanes.get(&before_at)) {
            (Some(mine), Some(theirs)) => !mine.iter().any(|lane| theirs.contains(lane)),
            _ => false,
        }
    }
}

/// An env's queue of calls.
#[derive(Default)]
pub(super) struct Admission {
    state: Mutex<State>,
    changed: Notify,
}

/// A call's place in the queue, held until it finishes or gives up.
pub(super) struct Ticket {
    admission: Arc<Admission>,
    at: u64,
}

impl Admission {
    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Queues a call of connection `generation` on `lanes`, `None` for one that runs alone.
    pub(super) fn admit(self: &Arc<Self>, lanes: Option<Vec<u32>>, generation: u32) -> Ticket {
        let mut state = self.lock();
        let at = state.next;
        state.next += 1;
        let whole = lanes.is_none();
        if let Some(lanes) = lanes {
            state.lanes.insert(at, lanes.into_boxed_slice());
        }
        state.unfinished.insert(at, Entry { whole, generation });
        drop(state);
        self.changed.notify_waiters();
        Ticket {
            admission: Arc::clone(self),
            at,
        }
    }

    fn may_run(&self, at: u64) -> bool {
        let state = self.lock();
        let Some(&me) = state.unfinished.get(&at) else {
            return true;
        };
        state
            .unfinished
            .range(..at)
            .all(|(&before_at, &before)| state.beside(at, me, before_at, before))
    }

    /// Whether no call is queued or running.
    pub(super) fn idle(&self) -> bool {
        self.lock().unfinished.is_empty()
    }

    /// Waits until no call is queued or running.
    pub(super) async fn until_idle(&self) {
        self.until(|unfinished| unfinished == 0).await;
    }

    /// Waits until the number of calls queued or running meets `done`.
    pub(super) async fn until(&self, done: impl Fn(usize) -> bool) {
        loop {
            let changed = self.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            if done(self.lock().unfinished.len()) {
                return;
            }
            changed.await;
        }
    }
}

impl Ticket {
    /// Waits for this call's turn.
    pub(super) async fn turn(&self) {
        loop {
            let changed = self.admission.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            if self.admission.may_run(self.at) {
                return;
            }
            changed.await;
        }
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        let mut state = self.admission.lock();
        state.unfinished.remove(&self.at);
        state.lanes.remove(&self.at);
        drop(state);
        self.admission.changed.notify_waiters();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn runs(ticket: &Ticket) -> bool {
        ticket.admission.may_run(ticket.at)
    }

    #[test]
    fn whole_calls_run_in_arrival_order_and_lane_calls_side_by_side_between_them() {
        let queue = Arc::new(Admission::default());
        let lane_a = queue.admit(Some(vec![0]), 1);
        let lane_b = queue.admit(Some(vec![1]), 1);
        let reset = queue.admit(None, 1);
        let lane_c = queue.admit(Some(vec![2]), 1);
        assert!(
            runs(&lane_a) && runs(&lane_b),
            "lane calls run side by side"
        );
        assert!(!runs(&reset), "a whole call waits for the calls before it");
        assert!(
            !runs(&lane_c),
            "a lane call waits for the whole call before it"
        );
        drop(lane_a);
        assert!(!runs(&reset));
        drop(lane_b);
        assert!(runs(&reset));
        assert!(!runs(&lane_c));
        drop(reset);
        assert!(runs(&lane_c));
        drop(lane_c);
        assert!(queue.idle());
    }

    #[test]
    fn a_later_whole_call_never_overtakes_an_earlier_one() {
        let queue = Arc::new(Admission::default());
        let reset = queue.admit(None, 1);
        let step = queue.admit(None, 1);
        assert!(runs(&reset));
        assert!(!runs(&step));
        drop(reset);
        assert!(runs(&step));
    }

    #[test]
    fn a_replacing_connection_waits_for_the_work_the_old_one_left_running() {
        let queue = Arc::new(Admission::default());
        let old = queue.admit(Some(vec![0]), 1);
        let new = queue.admit(Some(vec![0]), 2);
        assert!(!runs(&new), "lane calls of two connections never overlap");
        drop(old);
        assert!(runs(&new));
    }

    #[test]
    fn a_lane_call_waits_for_an_earlier_call_on_one_of_its_lanes() {
        let queue = Arc::new(Admission::default());
        let play = queue.admit(Some(vec![1]), 1);
        let other = queue.admit(Some(vec![0, 2]), 1);
        let reset = queue.admit(Some(vec![1]), 1);
        assert!(runs(&other), "calls on other lanes run beside it");
        assert!(!runs(&reset), "a call on the same lane waits for it");
        drop(play);
        assert!(runs(&reset));
    }

    #[tokio::test]
    async fn a_call_that_gives_up_while_queued_frees_its_place() {
        let queue = Arc::new(Admission::default());
        let running = queue.admit(None, 1);
        let abandoned = queue.admit(None, 1);
        let next = queue.admit(None, 1);
        drop(abandoned);
        drop(running);
        next.turn().await;
        drop(next);
        queue.until_idle().await;
    }
}
