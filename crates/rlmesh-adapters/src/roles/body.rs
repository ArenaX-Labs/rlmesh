//! Projected gravity is no role but the `gravity_xyz` encoding of [`BASE_ROT`]. Base linear
//! velocity is left out on purpose: a real robot has only an estimate of it.

use super::registry::{DimLaw, RoleDef};

pub const BASE_ANG_VEL: &str = "proprio/base_ang_vel";
pub const BASE_ROT: &str = "proprio/base_rot";
pub const COMMAND_BASE_VEL: &str = "command/base_vel";

pub const ROLES: &[RoleDef] = &[
    RoleDef {
        name: BASE_ANG_VEL,
        dim: DimLaw::Fixed(3),
        doc: "base angular velocity (gyro)",
    },
    RoleDef {
        name: BASE_ROT,
        dim: DimLaw::ByEncoding,
        doc: "base orientation",
    },
    RoleDef {
        name: COMMAND_BASE_VEL,
        dim: DimLaw::Fixed(3),
        doc: "commanded base velocity [vx, vy, wz]",
    },
];
