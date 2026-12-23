use crate::path::NodePath;

#[derive(Debug, Clone, PartialEq)]
pub struct EnvText {
    pub source: NodePath,
    pub role: String,
}
