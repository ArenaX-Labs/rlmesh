use crate::binder::path::NodePath;

#[derive(Debug, Clone, PartialEq)]
pub struct CustomPlan {
    pub placement: NodePath,
    pub placement_key: String,
    /// A name only the host can resolve; nothing here imports or runs it.
    pub transform: String,
}
