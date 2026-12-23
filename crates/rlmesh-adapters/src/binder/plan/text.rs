use crate::binder::path::NodePath;

#[derive(Debug, Clone, PartialEq)]
pub struct TextPlan {
    pub placement: NodePath,
    pub source: Option<NodePath>,
    pub list: bool,
    pub fill: Option<String>,
}
