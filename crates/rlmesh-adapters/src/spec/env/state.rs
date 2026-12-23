use crate::path::NodePath;
use crate::spec::AcceptSet;
use crate::spec::FrameRef;
use crate::spec::rotations::RotationEncoding;

#[derive(Debug, Clone, PartialEq)]
pub struct EnvState {
    pub source: NodePath,
    pub role: String,
    pub part: Option<String>,
    /// Set when this is one field of a flat leaf.
    pub slice_offset: Option<u32>,
    pub dim: Option<u32>,
    /// The first known entry is the env's own.
    pub encoding: Option<AcceptSet<RotationEncoding>>,
    pub range: Option<(f64, f64)>,
    pub frame: Option<FrameRef>,
    pub provenance: Option<FrameRef>,
    pub labels: Option<Vec<String>>,
    pub polarity: Option<crate::spec::Polarity>,
    pub unit: Option<f64>,
}
