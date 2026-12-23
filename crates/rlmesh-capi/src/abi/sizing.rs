#![allow(unsafe_code)]
use super::status::CapiError;
mod inputs;

/// A C input whose restricted representations are fully described here.
///
/// # Safety
/// Every bool field (including nested fields) must be listed, every other field must accept all
/// initialized byte representations, and the all-zero byte pattern must be a valid `T` (it stands
/// in for fields a smaller `struct_size` leaves out).
pub(crate) unsafe trait SizedInput: Copy {
    const BOOL_FIELDS: &'static [(usize, &'static str)];
    const MIN_SIZE: usize = std::mem::size_of::<Self>();
    const APPENDED_ENDS: &'static [usize] = &[];
}

pub(crate) unsafe fn read<T: SizedInput>(
    ptr: *const T,
    name: &str,
) -> Result<Option<T>, CapiError> {
    if ptr.is_null() {
        return Ok(None);
    }
    let size = unsafe { ptr.cast::<usize>().read_unaligned() };
    let own = std::mem::size_of::<T>();
    if size < T::MIN_SIZE {
        return Err(CapiError::invalid_arg(format!(
            "{name}.struct_size {size} is below its minimum {}",
            T::MIN_SIZE
        )));
    }
    if size < own && size != T::MIN_SIZE && !T::APPENDED_ENDS.contains(&size) {
        return Err(CapiError::invalid_arg(format!(
            "{name}.struct_size {size} ends inside a field"
        )));
    }
    if size > own {
        let tail = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>().add(own), size - own) };
        if let Some(offset) = tail.iter().position(|&b| b != 0) {
            return Err(CapiError::type_error(format!(
                "{name} sets byte {} past the {own} this library knows",
                own + offset
            )));
        }
    }
    let mut value = std::mem::MaybeUninit::<T>::zeroed();
    let bytes = value.as_mut_ptr().cast::<u8>();
    // SAFETY: the caller declared `size` readable bytes, and `value` holds `own`.
    unsafe { std::ptr::copy_nonoverlapping(ptr.cast::<u8>(), bytes, size.min(own)) };
    for &(offset, field) in T::BOOL_FIELDS {
        // SAFETY: inside `value`, whose bytes are all initialized. A bool field is read as a u8, since
        // C may have put any byte there.
        if unsafe { bytes.add(offset).read() } > 1 {
            return Err(CapiError::invalid_arg(format!(
                "{name}.{field} has an invalid bool byte at offset {offset}"
            )));
        }
    }
    // SAFETY: zero is valid for every field (trait contract), and the bools are checked.
    Ok(Some(unsafe { value.assume_init() }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::status::RLMeshStatus;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Options {
        struct_size: usize,
        count: u64,
        flag: bool,
        _reserved: [u8; 7],
        added: u64,
        latest: u64,
    }
    const MIN: usize = std::mem::offset_of!(Options, added);
    // SAFETY: `flag` is the one bool, and zero is valid for every field.
    unsafe impl SizedInput for Options {
        const BOOL_FIELDS: &'static [(usize, &'static str)] =
            &[(std::mem::offset_of!(Options, flag), "flag")];
        const MIN_SIZE: usize = MIN;
        const APPENDED_ENDS: &'static [usize] = &[std::mem::offset_of!(Options, latest)];
    }
    #[repr(C)]
    struct Newer {
        known: Options,
        tail: [u8; 8],
    }

    fn sized(struct_size: usize) -> Newer {
        Newer {
            known: Options {
                struct_size,
                count: 3,
                flag: true,
                _reserved: [0; 7],
                added: 5,
                latest: 7,
            },
            tail: [0; 8],
        }
    }
    fn read_it(newer: &Newer) -> Result<Options, CapiError> {
        // SAFETY: every size the tests declare is inside `newer`.
        unsafe { read(std::ptr::from_ref(newer).cast(), "Options") }.map(Option::unwrap)
    }
    fn refused(newer: &Newer, status: RLMeshStatus, says: &str) {
        let error = read_it(newer).err().unwrap();
        assert!(error.message.contains(says), "{}", error.message);
        assert!(error.status == status, "{}", error.message);
    }

    #[test]
    fn a_struct_is_read_by_the_size_its_caller_declares() {
        assert!(matches!(
            unsafe { read::<Options>(std::ptr::null(), "Options") },
            Ok(None)
        ));
        let own = std::mem::size_of::<Options>();
        for (size, added, latest) in [(MIN, 0, 0), (MIN + 8, 5, 0), (own, 5, 7), (own + 8, 5, 7)] {
            let options = read_it(&sized(size)).ok().unwrap();
            assert_eq!((options.count, options.flag), (3, true));
            assert_eq!((options.added, options.latest), (added, latest), "{size}");
        }
        for size in [0, MIN - 1] {
            refused(
                &sized(size),
                RLMeshStatus::InvalidArgument,
                "below its minimum",
            );
        }
        for size in [MIN + 1, own - 1] {
            refused(
                &sized(size),
                RLMeshStatus::InvalidArgument,
                "ends inside a field",
            );
        }
    }

    #[test]
    fn a_byte_past_what_this_library_knows_is_refused() {
        let own = std::mem::size_of::<Options>();
        for i in 0..8 {
            let mut newer = sized(own + 8);
            newer.tail[i] = 1;
            refused(
                &newer,
                RLMeshStatus::Type,
                &format!("sets byte {}", own + i),
            );
        }
    }

    #[test]
    fn a_bool_byte_other_than_zero_and_one_is_refused() {
        let mut bytes = std::mem::MaybeUninit::new(sized(std::mem::size_of::<Options>()));
        // SAFETY: the byte is inside the struct, and only `read` looks at it as a u8.
        let error = unsafe {
            let flag = std::mem::offset_of!(Options, flag);
            bytes.as_mut_ptr().cast::<u8>().add(flag).write(2);
            read::<Options>(bytes.as_ptr().cast(), "Options")
        };
        assert!(error.err().unwrap().message.contains("Options.flag"));
    }
}
