use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::{Mutex, PoisonError};

/// Calls `call` with the value of `slot` taken out, so that nobody waits for the lock meanwhile,
/// and puts it back, after a panic too. `None` while another call has it.
pub fn lend<T, R>(slot: &Mutex<Option<T>>, call: impl FnOnce(&mut T) -> R) -> Option<R> {
    let open = || slot.lock().unwrap_or_else(PoisonError::into_inner);
    let mut value = open().take()?;
    let out = catch_unwind(AssertUnwindSafe(|| call(&mut value)));
    *open() = Some(value);
    Some(out.unwrap_or_else(|panic| resume_unwind(panic)))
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
}
