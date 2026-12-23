use crate::binder::frames::FrameRef;
use crate::binder::path::NodePath;
use rlmesh_protocol::spec::rotation::{Matrix, Rotation};
use rlmesh_protocol::wire::part::DType;

/// The raw output, before the actuator's own scale and offset.
#[derive(Debug, Clone, PartialEq)]
pub struct PreviousAction {
    pub role: String,
    pub start: u32,
    pub stop: u32,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct StatePiece {
    pub source: NodePath,
    /// The field's place in a flat leaf, sliced out before any conversion.
    pub src_offset: Option<u32>,
    pub src_dim: Option<u32>,
    pub src_encoding: Option<Rotation>,
    pub dst_encoding: Option<Rotation>,
    /// `R_out = R_in @ post_rotate`, before the value is re-encoded.
    pub post_rotate: Option<Matrix>,
    pub dim: Option<u32>,
    pub index: Option<u32>,
    pub src_range: Option<(f64, f64)>,
    pub dst_range: Option<(f64, f64)>,
    /// `flip - v`, after the range map: the target range's `low + high`, else 0.
    pub flip: Option<f64>,
    /// The env's unit over the model's, net of the gain between them. Applied after `flip` and
    /// before the scale, which is on the model's side of the unit.
    pub unit_factor: Option<f64>,
    pub scale: Option<f64>,
    pub offset: Option<f64>,
    pub axis_scale: Option<Vec<f64>>,
    pub axis_offset: Option<Vec<f64>>,
    /// The source index of each output axis.
    pub gather: Option<Vec<u32>>,
    pub labels: Option<Vec<String>>,
    /// Before `axis_scale` and `axis_offset`.
    pub fill: Option<f64>,
    /// The role a fill stands in for; `None` for a constant the model declared.
    pub absent_role: Option<String>,
    pub previous: Option<PreviousAction>,
    pub frame: Option<FrameRef>,
    pub provenance: Option<FrameRef>,
    pub part: Option<String>,
    /// A step whose value has another width is an error.
    pub width: Option<u32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StatePlan {
    pub placement: NodePath,
    pub pieces: Vec<StatePiece>,
    /// After the clip, so padding stays zero.
    pub pad_to: Option<u32>,
    pub clip: Option<(f64, f64)>,
    pub native_width: Option<u32>,
    pub dtype: DType,
    pub reshape: Option<Vec<i64>>,
    pub list: bool,
}
