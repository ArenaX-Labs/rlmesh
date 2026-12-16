use crate::{Result, Value};
use std::{
    fmt,
    hash::{Hash, Hasher},
    sync::Arc,
};

type Transform = dyn Fn(&Value) -> Result<Value> + Send + Sync;

/// A callback a spec names: a custom input, given the raw observation, or one arm of a custom
/// encoding, given a flat rotation vector. Register it with
/// [`register_entrypoint`](crate::ext::register_entrypoint) under the name the spec carries.
/// Clones and equality retain its construction identity.
#[derive(Clone)]
pub struct ObsTransform(Arc<Transform>);

impl<F: Fn(&Value) -> Result<Value> + Send + Sync + 'static> From<F> for ObsTransform {
    fn from(f: F) -> Self {
        Self(Arc::new(f))
    }
}

impl ObsTransform {
    pub(crate) fn call(&self, value: &Value) -> Result<Value> {
        (self.0)(value)
    }
}

impl PartialEq for ObsTransform {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for ObsTransform {}

impl Hash for ObsTransform {
    fn hash<H: Hasher>(&self, h: &mut H) {
        (Arc::as_ptr(&self.0) as *const ()).hash(h)
    }
}

impl fmt::Debug for ObsTransform {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<ObsTransform {:p}>", Arc::as_ptr(&self.0))
    }
}
