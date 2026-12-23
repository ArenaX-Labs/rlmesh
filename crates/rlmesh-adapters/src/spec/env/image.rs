use crate::path::NodePath;
use crate::spec::layouts::ImageLayout;

#[derive(Debug, Clone, PartialEq)]
pub struct EnvImage {
    pub source: NodePath,
    pub role: String,
    pub part: Option<String>,
    pub layout: ImageLayout,
    pub upside_down: bool,
    pub height: u32,
    pub width: u32,
    pub channels: u32,
    /// `None` when the space's bounds are infinite or differ between pixels.
    pub value_range: Option<(f64, f64)>,
}
