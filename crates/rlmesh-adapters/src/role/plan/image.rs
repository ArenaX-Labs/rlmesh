use crate::role::path::NodePath;
use crate::spec::StackPad;
use rlmesh_protocol::spec::controller::{ImageLayout, Resample};
use rlmesh_protocol::spec::plan::Fit;
use rlmesh_protocol::wire::part::DType;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CropPlan {
    /// Of each side; the square root of `area`.
    pub fraction: f64,
    pub area: Option<f64>,
    /// Whole pixels cut before the resize, rather than a box the resize samples through.
    pub slice: bool,
    /// For `describe` only: a step cuts from the frame it is handed.
    pub cut: Option<(u32, u32)>,
}

#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ImagePlan {
    pub placement: NodePath,
    pub source: NodePath,
    pub src_layout: ImageLayout,
    pub dst_layout: ImageLayout,
    pub flip: bool,
    pub size: Option<(u32, u32)>,
    pub fit: Fit,
    pub resample: Resample,
    pub dtype: DType,
    pub normalize: Option<(f64, f64)>,
    pub lead_dims: u32,
    /// Maps a float image into 8 bits; `None` reads it as `[0, 1]`.
    pub src_range: Option<(f64, f64)>,
    pub stack: u32,
    /// `(height, width, channels)` of a frame the env does not have. It goes through the plan like
    /// a real one.
    pub zero_fill: Option<(u32, u32, u32)>,
    /// The raw 8-bit level, before the normalisation.
    pub fill: u8,
    /// Applied to the upright frame, before the crop and the resize.
    pub jpeg_quality: Option<u8>,
    pub crop: Option<CropPlan>,
    /// After the crop and the resize, before the cast.
    pub swap_rb: bool,
    pub render: Option<(u32, u32)>,
    /// Steps back from the current one, oldest first.
    pub offsets: Option<Vec<i32>>,
    pub stack_pad: StackPad,
    /// `0` when the env's camera size is unknown.
    pub frame_bytes: u64,
    pub role_rebound: Option<(String, String)>,
    pub part: Option<String>,
}
