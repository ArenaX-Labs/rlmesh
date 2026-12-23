use crate::binder::frames::FrameRef;
use crate::spec::Actuator;
use rlmesh_protocol::spec::rotation::Rotation;

#[derive(Debug, Clone, PartialEq)]
pub struct ActionSegment {
    pub role: Option<String>,
    pub start: u32,
    pub stop: u32,
    pub src_encoding: Option<Rotation>,
    pub dst_encoding: Option<Rotation>,
    pub src_range: Option<(f64, f64)>,
    pub dst_range: Option<(f64, f64)>,
    /// The model's corrections, applied before the env's: each side corrects in its own convention.
    pub model_scale: Option<f64>,
    pub model_offset: Option<f64>,
    pub model_axis_scale: Option<Vec<f64>>,
    pub model_axis_offset: Option<Vec<f64>>,
    pub model_invert: bool,
    pub model_threshold: Option<f64>,
    /// The model's unit over the env's, net of the gain between them. Applied after the model's
    /// corrections, before `flip`.
    pub unit_factor: Option<f64>,
    /// Reverses the command as `invert` does: `low + high - v`, but a sign change without a range
    /// and in a binary decision.
    pub flip: Option<f64>,
    pub scale: Option<f64>,
    pub offset: Option<f64>,
    pub axis_scale: Option<Vec<f64>>,
    pub axis_offset: Option<Vec<f64>>,
    pub invert: bool,
    pub threshold: Option<f64>,
    /// The model index that drives each env axis.
    pub scatter: Option<Vec<u32>>,
    pub labels: Option<Vec<String>>,
    pub model_labels: Option<Vec<String>>,
    pub binarize: bool,
    /// The finite range the value is in once range and rotation are bridged: the env's, else the
    /// model's. `invert` mirrors in it and a binary command splits at its middle; `None` puts both
    /// at zero.
    pub working_range: Option<(f64, f64)>,
    /// The env's own range ends only where that range is not symmetric about zero.
    pub binary_levels: (f64, f64),
    /// The env's range, applied last.
    pub clip: Option<(f64, f64)>,
    pub frame: Option<FrameRef>,
    pub reference: Option<FrameRef>,
    pub part: Option<String>,
    /// `(width, value)`: reads nothing from the model.
    pub fill: Option<(u32, f64)>,
}

impl ActionSegment {
    /// Emits the actuator's `fill` and reads nothing.
    pub fn filled(env: &Actuator) -> Self {
        Self {
            role: env.role.clone(),
            start: 0,
            stop: 0,
            src_encoding: None,
            dst_encoding: None,
            src_range: None,
            dst_range: None,
            model_scale: None,
            model_offset: None,
            model_axis_scale: None,
            model_axis_offset: None,
            model_invert: false,
            model_threshold: None,
            unit_factor: None,
            flip: None,
            scale: None,
            offset: None,
            axis_scale: None,
            axis_offset: None,
            invert: false,
            threshold: None,
            scatter: None,
            labels: env.labels.clone(),
            model_labels: None,
            binarize: false,
            working_range: None,
            binary_levels: (-1.0, 1.0),
            clip: None,
            frame: None,
            reference: None,
            part: env.part.clone(),
            fill: Some((env.dim, env.fill)),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ActionPlan {
    pub segments: Vec<ActionSegment>,
    pub clip: Option<(f64, f64)>,
    pub in_dim: u32,
    /// A value that is not finite makes the whole action infinite, for the env to drop: it is never
    /// thresholded, clamped or converted into a command.
    pub drops_nonfinite: bool,
}
