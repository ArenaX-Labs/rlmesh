//! Lossy fits a binding applies only when allowed, and records by name.

#[allow(unused_imports)]
use crate::prelude::*;

use core::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Projection {
    DropAction,
    SelectState,
    RebindCamera,
    FlipGripper,
    ConvertUnits,
    ChangeRate,
}

impl Projection {
    pub const ALL: [Self; 6] = [
        Self::DropAction,
        Self::SelectState,
        Self::RebindCamera,
        Self::FlipGripper,
        Self::ConvertUnits,
        Self::ChangeRate,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::DropAction => "drop_action",
            Self::SelectState => "select_state",
            Self::RebindCamera => "rebind_camera",
            Self::FlipGripper => "flip_gripper",
            Self::ConvertUnits => "convert_units",
            Self::ChangeRate => "change_rate",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|p| p.name() == name)
    }
}

impl fmt::Display for Projection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}
