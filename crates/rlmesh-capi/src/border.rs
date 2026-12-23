//! The pointers C passes. Outside the tests only C can make an [`Out`], and Rust makes a [`Handle`]
//! only through the unsafe [`Handle::of`], so the methods rely on what `rlmesh.h` asks of a caller.
#![allow(unsafe_code)]

use crate::abi::status::CapiError;

/// Where C wants a result: NULL, or writable storage for a `T`.
#[repr(transparent)]
pub struct Out<T>(*mut T);
impl<T> Copy for Out<T> {}
impl<T> Clone for Out<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Out<T> {
    pub(crate) fn is_null(self) -> bool {
        self.0.is_null()
    }
    pub(crate) fn check(self) -> Result<(), CapiError> {
        if self.is_null() {
            return Err(CapiError::invalid_arg("null out"));
        }
        Ok(())
    }
    pub(crate) fn write(self, value: T) -> Result<(), CapiError> {
        self.check()?;
        // SAFETY: the header asks for writable storage, and `write` never reads what it held.
        unsafe { self.0.write(value) };
        Ok(())
    }
}
impl<T> Out<*mut T> {
    pub(crate) fn clear(self) -> Result<(), CapiError> {
        self.write(std::ptr::null_mut())
    }
    /// Hands C a new handle, which it frees.
    pub(crate) fn give(self, value: T) -> Result<(), CapiError> {
        self.check()?;
        self.write(Box::into_raw(Box::new(value)))
    }
}
impl<T: Copy> Out<T> {
    /// Copies all of `values`, where C wants an array and says how many it has room for. NULL with no
    /// room asks for the length alone.
    pub(crate) fn copy_from(
        self,
        values: &[T],
        room: usize,
        out_len: Out<usize>,
    ) -> Result<(), CapiError> {
        out_len.write(values.len())?;
        if self.is_null() && room == 0 {
            return Ok(());
        }
        if room < values.len() {
            return Err(CapiError::invalid_arg(format!(
                "buffer holds {room} entries, {} needed",
                values.len()
            )));
        }
        if !values.is_empty() {
            self.check()?;
            // SAFETY: the header asks for `room` writable elements, no fewer than `values` has.
            unsafe { std::ptr::copy_nonoverlapping(values.as_ptr(), self.0, values.len()) };
        }
        Ok(())
    }
    /// Fills a struct whose caller set its `struct_size`, which stays as it is.
    pub(crate) fn write_sized(self, mut value: T, name: &str) -> Result<(), CapiError> {
        self.check()?;
        // SAFETY: the header asks for `struct_size` to be set, and it is every such struct's first field.
        let size = unsafe { self.0.cast::<usize>().read_unaligned() };
        if size < std::mem::size_of::<T>() {
            return Err(CapiError::invalid_arg(format!(
                "{name}.struct_size is below its minimum"
            )));
        }
        // SAFETY: C's storage holds `size` bytes, which `value` fits in.
        unsafe {
            std::ptr::from_mut(&mut value)
                .cast::<usize>()
                .write_unaligned(size);
            self.0.write_unaligned(value);
        }
        Ok(())
    }
}

/// A handle C lends for the call: NULL, or one this library made and nobody has freed.
#[repr(transparent)]
pub struct Handle<T>(*const T);
impl<T> Copy for Handle<T> {}
impl<T> Clone for Handle<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Handle<T> {
    /// # Safety
    /// `ptr` came from C as a handle to a `T`, and the call it came with is still running.
    pub(crate) unsafe fn of(ptr: *const T) -> Self {
        Self(ptr)
    }
    pub(crate) fn as_ptr(self) -> *const T {
        self.0
    }
    /// The reference lasts as long as the argument it is read from, which is the call.
    pub(crate) fn get(&self) -> Option<&T> {
        // SAFETY: the header asks for NULL or a live handle, and handles are never written through.
        unsafe { self.0.as_ref() }
    }
    pub(crate) fn require(&self, what: &str) -> Result<&T, CapiError> {
        self.get()
            .ok_or_else(|| CapiError::invalid_arg(format!("null {what}")))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn out_to<T>(slot: *mut T) -> Out<T> {
        Out(slot)
    }
    pub(crate) fn lend<T>(ptr: *const T) -> Handle<T> {
        Handle(ptr)
    }

    #[test]
    fn a_result_is_written_without_dropping_what_the_storage_held() {
        struct CountDrop<'a>(&'a std::cell::Cell<usize>);
        impl Drop for CountDrop<'_> {
            fn drop(&mut self) {
                self.0.set(self.0.get() + 1);
            }
        }
        let drops = std::cell::Cell::new(0);
        let mut storage = std::mem::MaybeUninit::<CountDrop<'_>>::uninit();
        assert!(Out(storage.as_mut_ptr()).write(CountDrop(&drops)).is_ok());
        assert_eq!(drops.get(), 0);
        // SAFETY: the write above initialized it.
        unsafe { storage.assume_init_drop() };
        assert_eq!(drops.get(), 1);
    }

    /// `rlmesh.h` declares plain pointers, so the types have to be passed as one.
    #[test]
    fn the_types_are_pointers_to_c() {
        fn same<A, B>() {
            assert_eq!(std::mem::size_of::<A>(), std::mem::size_of::<B>());
            assert_eq!(std::mem::align_of::<A>(), std::mem::align_of::<B>());
        }
        same::<Out<u8>, *mut u8>();
        same::<Handle<String>, *const String>();
        extern "C" fn takes(first: u32, handle: Handle<u32>, out: Out<u32>) -> bool {
            handle.get().is_some_and(|n| out.write(first + n).is_ok())
        }
        // SAFETY: `repr(transparent)` gives both signatures one ABI.
        let raw: extern "C" fn(u32, *const u32, *mut u32) -> bool = unsafe {
            std::mem::transmute(takes as extern "C" fn(u32, Handle<u32>, Out<u32>) -> bool)
        };
        let mut sum = 0;
        assert!(raw(1, &2, &mut sum) && sum == 3);
        assert!(!raw(1, std::ptr::null(), &mut sum));
    }
}
