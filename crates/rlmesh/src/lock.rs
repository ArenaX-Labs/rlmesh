//! A mutex for bindings. In debug builds a thread counts how many it holds, so that a binding can
//! check that it holds none when it asks for its language's own lock.

use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::PoisonError;

#[cfg(debug_assertions)]
pub use counted::{Mutex, MutexGuard};
#[cfg(not(debug_assertions))]
pub use std::sync::{Mutex, MutexGuard};

/// Whether this thread holds a [`Mutex`]. Always `false` in a release build.
pub fn holds_one() -> bool {
    #[cfg(debug_assertions)]
    return counted::HELD.get() > 0;
    #[cfg(not(debug_assertions))]
    return false;
}

/// Calls `call` with the value of `slot` taken out, so that nobody waits for the lock meanwhile,
/// and puts it back, after a panic too. `None` while another call has it.
pub fn lend<T, R>(slot: &Mutex<Option<T>>, call: impl FnOnce(&mut T) -> R) -> Option<R> {
    let open = || slot.lock().unwrap_or_else(PoisonError::into_inner);
    let mut value = open().take()?;
    let out = catch_unwind(AssertUnwindSafe(|| call(&mut value)));
    *open() = Some(value);
    Some(out.unwrap_or_else(|panic| resume_unwind(panic)))
}

#[cfg(debug_assertions)]
#[allow(missing_docs)]
mod counted {
    use std::cell::Cell;
    use std::ops::{Deref, DerefMut};
    use std::sync::{LockResult, PoisonError, TryLockError, TryLockResult};

    thread_local! {
        pub(super) static HELD: Cell<usize> = const { Cell::new(0) };
    }

    #[derive(Debug, Default)]
    pub struct Mutex<T>(std::sync::Mutex<T>);

    #[derive(Debug)]
    pub struct MutexGuard<'a, T>(std::sync::MutexGuard<'a, T>);

    impl<T> Mutex<T> {
        pub const fn new(value: T) -> Self {
            Self(std::sync::Mutex::new(value))
        }

        pub fn lock(&self) -> LockResult<MutexGuard<'_, T>> {
            let guard = self.0.lock();
            HELD.set(HELD.get() + 1);
            guard
                .map(MutexGuard)
                .map_err(|poisoned| PoisonError::new(MutexGuard(poisoned.into_inner())))
        }

        pub fn try_lock(&self) -> TryLockResult<MutexGuard<'_, T>> {
            let guard = match self.0.try_lock() {
                Ok(guard) => Ok(MutexGuard(guard)),
                Err(TryLockError::Poisoned(poisoned)) => Err(TryLockError::Poisoned(
                    PoisonError::new(MutexGuard(poisoned.into_inner())),
                )),
                Err(TryLockError::WouldBlock) => return Err(TryLockError::WouldBlock),
            };
            HELD.set(HELD.get() + 1);
            guard
        }

        pub fn get_mut(&mut self) -> LockResult<&mut T> {
            self.0.get_mut()
        }
    }

    impl<T> Drop for MutexGuard<'_, T> {
        fn drop(&mut self) {
            HELD.set(HELD.get() - 1);
        }
    }

    impl<T> Deref for MutexGuard<'_, T> {
        type Target = T;

        fn deref(&self) -> &T {
            &self.0
        }
    }

    impl<T> DerefMut for MutexGuard<'_, T> {
        fn deref_mut(&mut self) -> &mut T {
            &mut self.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lent_value_comes_back_after_a_panic_too() {
        let slot = Mutex::new(Some(1));
        let twice = lend(&slot, |value| {
            *value += 1;
            lend(&slot, |_| ())
        });
        assert_eq!(twice, Some(None));
        catch_unwind(AssertUnwindSafe(|| lend(&slot, |_| panic!("no")))).unwrap_err();
        assert_eq!(lend(&slot, |value| *value), Some(2));
    }

    #[cfg(debug_assertions)]
    #[test]
    fn a_thread_knows_whether_it_holds_one() {
        let (a, b) = (Mutex::new(1), Mutex::new(2));
        let first = a.lock().unwrap();
        *b.lock().unwrap() += 1;
        assert!(holds_one() && !std::thread::spawn(holds_one).join().unwrap());
        drop(first);
        assert!(!holds_one());
    }
}
