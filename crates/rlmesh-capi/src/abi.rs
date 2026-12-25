#![allow(unsafe_code)]

pub(crate) mod sizing;
pub(crate) mod status;

/// Exports the function that frees a handle, or does nothing for NULL.
macro_rules! free {
    ($(#[$doc:meta])* $name:ident, $ty:ty) => {
        $(#[$doc])*
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(handle: *mut $ty) {
            crate::abi::status::guard_value((), || {
                if !handle.is_null() {
                    // SAFETY: the header asks for a handle this library made and nobody has freed.
                    drop(unsafe { Box::from_raw(handle) });
                }
            });
        }
    };
}
pub(crate) use free;

pub(crate) fn ignore_sigpipe() {
    #[cfg(unix)]
    {
        // A C/C++ host keeps the default SIGPIPE action (terminate), and vectored socket writes cannot opt out,
        // so a peer hanging up mid-write would kill the host instead of failing the write with `EPIPE`.
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            // SAFETY: querying and then setting the process signal disposition;
            // both calls take valid pointers or constants.
            unsafe {
                let mut current: libc::sigaction = std::mem::zeroed();
                if libc::sigaction(libc::SIGPIPE, std::ptr::null(), &mut current) == 0
                    && current.sa_sigaction == libc::SIG_DFL
                {
                    libc::signal(libc::SIGPIPE, libc::SIG_IGN);
                }
            }
        });
    }
}

pub const RLMESH_ABI_VERSION: u32 = 7;

#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_abi_version() -> u32 {
    RLMESH_ABI_VERSION
}
