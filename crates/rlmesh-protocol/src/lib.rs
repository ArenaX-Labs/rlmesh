//! The sans-IO core of a real-time RLMesh session: no runtime, sockets, threads, clock reads or
//! randomness. Every time is an injected nanosecond count.

#![warn(missing_docs)]
#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

#[cfg(all(test, feature = "std"))]
mod testing;

mod prelude {
    // Unused where `std` is in the graph: its inherent methods win over the trait's.
    #[cfg(not(feature = "std"))]
    #[allow(unused_imports)]
    pub(crate) use crate::float::F64Ext;
    pub(crate) use alloc::boxed::Box;
    pub(crate) use alloc::string::{String, ToString};
    pub(crate) use alloc::vec::Vec;
    pub(crate) use alloc::{format, vec};
}

// `std`'s maths calls round the last bit differently from `libm`; host and device must agree bit for bit.
pub(crate) mod math {
    pub(crate) fn sin(x: f64) -> f64 {
        libm::sin(x)
    }
    #[cfg(test)]
    pub(crate) fn cos(x: f64) -> f64 {
        libm::cos(x)
    }
    pub(crate) fn sin_cos(x: f64) -> (f64, f64) {
        libm::sincos(x)
    }
    pub(crate) fn atan2(y: f64, x: f64) -> f64 {
        libm::atan2(y, x)
    }
    pub(crate) fn hypot(x: f64, y: f64) -> f64 {
        libm::hypot(x, y)
    }
}

#[cfg(not(feature = "std"))]
#[allow(dead_code)]
mod float {
    pub(crate) trait F64Ext: Sized {
        fn floor(self) -> Self;
        fn ceil(self) -> Self;
        fn round(self) -> Self;
        fn round_ties_even(self) -> Self;
        fn trunc(self) -> Self;
        fn fract(self) -> Self;
        fn sqrt(self) -> Self;
        fn powi(self, n: i32) -> Self;
    }

    impl F64Ext for f64 {
        fn floor(self) -> Self {
            libm::floor(self)
        }
        fn ceil(self) -> Self {
            libm::ceil(self)
        }
        fn round(self) -> Self {
            libm::round(self)
        }
        fn round_ties_even(self) -> Self {
            libm::rint(self)
        }
        fn trunc(self) -> Self {
            libm::trunc(self)
        }
        fn fract(self) -> Self {
            self - libm::trunc(self)
        }
        fn sqrt(self) -> Self {
            libm::sqrt(self)
        }
        fn powi(self, n: i32) -> Self {
            libm::pow(self, f64::from(n))
        }
    }
}

pub mod auth;
pub mod authority;
pub mod cache;
pub mod channel;
pub mod chunk_schedule;
pub mod clock;
pub mod crypto;
pub mod datagram;
pub mod edge;
pub mod lease;
pub mod schedule;
pub mod segments;
pub mod spec;
pub mod stream;
pub mod wire;

pub use authority::{Authority, AuthorityConfig, AuthorityEvent, DetachReason, Identity};
pub use cache::{Cached, InputCache, InputSnapshot, Skip, Snapshot};
pub use clock::{OffsetEstimate, OffsetEstimator, OffsetEstimatorConfig};
pub use lease::{LeaseChange, LeaseClient, LeaseError, LeaseGroup, LeaseState};
pub use schedule::{InputStats, PhaseAlign, RunEvent, RunStats, SkipReason, StartSchedule};
pub use stream::SampleStats;
