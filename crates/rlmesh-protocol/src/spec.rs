//! The physical-AI layer: only this module knows what a part's kind means.

#[allow(unused_imports)]
use crate::prelude::*;

pub mod apply;
pub mod bind;
pub mod canonical;
pub mod contract;
pub mod controller;
pub mod convert;
pub mod explain;
pub mod image;
pub mod kinds;
pub mod normalise;
pub mod plan;
pub mod projection;
pub mod rotation;
pub mod selector;
pub mod units;
pub mod view;

pub use bind::{BindError, Binding, Refusal, Target, bind, bind_in};
pub use controller::{ControllerSpec, RunOptions};
pub use kinds::Kind;
pub use normalise::{normalise, normalise_within};
pub use projection::Projection;
pub use rotation::Rotation;
pub use units::Quantity;
