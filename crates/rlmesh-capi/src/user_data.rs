#![allow(unsafe_code)]
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};

pub(crate) type Free = unsafe extern "C" fn(*mut c_void);

/// A pointer from C and the function that frees it.
pub(crate) struct UserData {
    ptr: *mut c_void,
    free: Option<Free>,
    owned: AtomicBool,
}
// SAFETY: the header asks that callback state and payloads may move between threads, and each owner
// serializes the callbacks that use them.
unsafe impl Send for UserData {}
unsafe impl Sync for UserData {}
impl UserData {
    pub(crate) fn new(ptr: *mut c_void, free: Option<Free>) -> Self {
        Self {
            ptr,
            free,
            owned: AtomicBool::new(true),
        }
    }
    /// Stays C's until [`own`](Self::own), for a constructor that may still fail.
    pub(crate) fn lent(ptr: *mut c_void, free: Option<Free>) -> Self {
        Self {
            ptr,
            free,
            owned: AtomicBool::new(false),
        }
    }
    pub(crate) fn own(&self) {
        self.owned.store(true, Ordering::Release);
    }
    pub(crate) fn is_owned(&self) -> bool {
        self.owned.load(Ordering::Acquire)
    }
    pub(crate) fn ptr(&self) -> *mut c_void {
        self.ptr
    }
    pub(crate) fn set_free(&mut self, free: Option<Free>) {
        self.free = free;
    }
    pub(crate) fn release(&self) {
        if self.owned.swap(false, Ordering::AcqRel)
            && let Some(free) = self.free
        {
            // SAFETY: C gave the function for this pointer, and only the call that takes `owned` runs it.
            unsafe { free(self.ptr) };
        }
    }
    /// Gives both back to C, which frees the pointer from here on.
    pub(crate) fn into_parts(self) -> (*mut c_void, Option<Free>) {
        self.owned.store(false, Ordering::Release);
        (self.ptr, self.free)
    }
}
impl Drop for UserData {
    fn drop(&mut self) {
        self.release();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C" fn count(ptr: *mut c_void) {
        unsafe { *ptr.cast::<u32>() += 1 };
    }

    #[test]
    fn c_state_is_freed_once_and_only_when_owned() {
        let mut freed = 0_u32;
        let ptr = std::ptr::from_mut(&mut freed).cast::<c_void>();
        let read = || unsafe { *ptr.cast::<u32>() };

        drop(UserData::lent(ptr, Some(count)));
        assert_eq!(read(), 0);
        assert_eq!(UserData::new(ptr, Some(count)).into_parts().0, ptr);
        assert_eq!(read(), 0);

        let owner = UserData::lent(ptr, Some(count));
        owner.own();
        owner.release();
        assert_eq!(read(), 1);
        drop(owner);
        assert_eq!(read(), 1);

        drop(UserData::new(ptr, Some(count)));
        assert_eq!(read(), 2);
    }
}
