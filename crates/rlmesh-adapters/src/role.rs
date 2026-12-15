//! The Gym binder: a model bound to a Gym env by role.
//!
//! A Gym env publishes its spaces plus sparse v1 tags that say what each leaf means (a role:
//! `image/primary`, `proprio/eef_rot` in `quat_xyzw`, `action/gripper`); a model declares the
//! payload it wants (a v1 `ModelSpec`). [`declare`] checks what the model's declaration alone
//! can get wrong, and [`bind()`] matches every model leaf and env actuator by role, part and
//! provenance. A declared target size, encoding or range is the consent to convert into it; the
//! lossy fits are the named
//! [`Projection`](rlmesh_protocol::spec::Projection)s a spec must allow. The result is a
//! [`Binding`](plan::Binding) of per-leaf plans that [`apply`] runs on every step.
//!
//! The realtime binder ([`spec::bind()`](rlmesh_protocol::spec::bind())) runs the same
//! conversions ([`spec::rotation`](rlmesh_protocol::spec::rotation),
//! [`spec::image`](rlmesh_protocol::spec::image), [`spec::convert`](rlmesh_protocol::spec::convert),
//! [`spec::apply`](rlmesh_protocol::spec::apply)) but matches by kind and path, and needs
//! `allow` for any conversion.
//!
//! - [`roles`]: the role vocabulary and its registry.
//! - [`frames`]: the `frame`, `reference` and `provenance` vocabularies.
//! - [`path`]: where a feature is read from and a model value lands.
//! - [`plan`]: the binding and its plans; [`apply`] runs them.

mod action;
pub mod apply;
mod bind;
mod custom;
mod describe;
mod error;
mod fmt;
pub mod frames;
mod image;
pub mod path;
pub mod plan;
pub mod roles;
mod state;
mod text;

pub use bind::{bind, declare};
pub use error::{Error, ErrorCode};
