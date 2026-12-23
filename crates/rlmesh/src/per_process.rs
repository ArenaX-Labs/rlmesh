#![allow(missing_docs)]

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

/// One value for each process. A forked child has its parent's too, but none of its threads: a
/// runtime does nothing there, a lock that one of them held stays held, and a value that one was
/// making is never done. So the child makes its own. The parent's is never dropped in it: a runtime
/// would wait for the threads.
pub struct PerProcess<T> {
    places: [Place<T>; PLACES],
    /// For the children of children beyond that.
    more: OnceLock<Box<Self>>,
}

const PLACES: usize = 8;

struct Place<T> {
    /// Taken before the value is made: a child sees whose it is, however far that has got.
    process: AtomicU32,
    value: OnceLock<T>,
}

impl<T> PerProcess<T> {
    #[allow(clippy::new_without_default)]
    pub const fn new() -> Self {
        Self {
            places: [const {
                Place {
                    process: AtomicU32::new(0),
                    value: OnceLock::new(),
                }
            }; PLACES],
            more: OnceLock::new(),
        }
    }

    pub fn get_or_init(&self, make: impl Fn() -> T) -> &T {
        self.get_or_init_in(std::process::id(), make)
    }

    fn get_or_init_in(&self, process: u32, make: impl Fn() -> T) -> &T {
        let mut all = self;
        loop {
            for place in &all.places {
                let taken =
                    place
                        .process
                        .compare_exchange(0, process, Ordering::AcqRel, Ordering::Acquire);
                if taken.map_or_else(|by| by == process, |_| true) {
                    return place.value.get_or_init(make);
                }
            }
            all = all.more.get_or_init(|| Box::new(Self::new()));
        }
    }
}

impl<T: Default> PerProcess<Mutex<T>> {
    pub fn lock(&self) -> MutexGuard<'_, T> {
        let own = self.get_or_init(Mutex::default);
        own.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use super::{Mutex, PLACES, PerProcess};

    #[test]
    fn each_process_has_a_value_of_its_own_and_keeps_it() {
        let values = PerProcess::new();
        let all = 1..=3 * PLACES as u32;
        for _ in 0..2 {
            for process in all.clone() {
                assert_eq!(
                    *values.get_or_init_in(process, || (process, "own")),
                    (process, "own")
                );
            }
        }
        assert_eq!(*values.get_or_init_in(2, || (0, "again")), (2, "own"));
    }

    #[test]
    fn a_child_waits_for_no_value_that_its_parent_was_making() {
        let values = PerProcess::new();
        let parents = *values.get_or_init_in(1, || {
            assert_eq!(*values.get_or_init_in(2, || "child's"), "child's");
            "parent's"
        });
        assert_eq!(parents, "parent's");
    }

    #[test]
    fn a_lock_held_at_the_fork_is_free_in_the_child() {
        let locks: PerProcess<Mutex<u32>> = PerProcess::new();
        let parent = locks.get_or_init_in(1, Mutex::default);
        let _held = parent.lock().unwrap();
        assert!(locks.get_or_init_in(2, Mutex::default).try_lock().is_ok());
    }
}
