mod space;
mod value;

pub(crate) use space::validate_box_at;
pub use space::{BoundSide, BoxSpaceBuilder, bound_scalar};
pub(crate) use value::conform_box;

#[cfg(test)]
mod tests;
