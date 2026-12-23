//! What a board links as a static library, built without std. `include/rlmesh_device.h` is its
//! text.

#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

pub mod address;
pub mod ffi;
pub mod heap;
pub mod map;
pub mod robot;
#[cfg(all(not(feature = "std"), target_os = "none"))]
mod sys;
pub mod timing;
