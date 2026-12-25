#![allow(unsafe_code)]

#[repr(C)]
pub struct RLMeshBytes {
    pub data: *mut u8,
    pub len: usize,
    pub cap: usize,
}

impl RLMeshBytes {
    pub(crate) fn from_vec(mut bytes: Vec<u8>) -> Self {
        // An empty `Vec`'s pointer is dangling, and C is promised NULL.
        if bytes.is_empty() {
            return Self {
                data: std::ptr::null_mut(),
                len: 0,
                cap: 0,
            };
        }
        let out = Self {
            data: bytes.as_mut_ptr(),
            len: bytes.len(),
            cap: bytes.capacity(),
        };
        std::mem::forget(bytes);
        out
    }
    pub(crate) unsafe fn into_vec(self) -> Vec<u8> {
        // Not a buffer of ours: `Vec::from_raw_parts` on it would be undefined behaviour, so it leaks.
        if self.data.is_null() || self.cap == 0 || self.cap < self.len {
            Vec::new()
        } else {
            unsafe { Vec::from_raw_parts(self.data, self.len, self.cap) }
        }
    }
}

/// # Safety
/// `bytes` must be a buffer this thread owns and has not freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_bytes_free(bytes: RLMeshBytes) {
    drop(unsafe { bytes.into_vec() });
}
