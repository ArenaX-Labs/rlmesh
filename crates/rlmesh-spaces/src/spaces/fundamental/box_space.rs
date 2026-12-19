mod space;
mod value;

pub use space::BoxSpaceBuilder;
pub(crate) use space::validate_box_at;
pub(crate) use value::conform_box;

#[cfg(test)]
mod tests;
