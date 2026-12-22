//! Which robot part each v1 role lives on: the one table a Gym env's tags
//! become parts by ([`GymMap`](super::GymMap)) and a lockstep robot's parts
//! become tags by ([`robot_env`](super::robot_env)).
//!
//! This table is part of the pair's wire: a driver rebuilds an env's parts from its spaces and
//! tags, and refuses any difference. The table of `spec_version` 1 is this file,
//! [`map`](super::map), `space_json.rs`, [`escape`](super::escape), `meta_json.rs`, the normaliser
//! (`rlmesh-protocol`'s `spec`) and the readers of spaces and tags in `rlmesh-adapters`
//! (`space_json.rs`, `spec/peer_tags.rs`).
//! `tests/vectors/gym_parts.txt` in `rlmesh-protocol` pins it; add a case for whatever it does not
//! show before you change the code.
//!
//! - The table of `spec_version` 1 never changes. A new role or kind goes into a new version,
//!   and the code of version 1 stays.
//! - A driver skips a tag key it does not know, with a warning, and refuses a tag value it cannot
//!   read, by name. So a new key may join the tags of version 1; a new value of an old one may not.
//! - An env describes itself by a newer table only to a driver whose hello lists the feature
//!   that names it, and by version 1 to every other.
//! - A driver reads an env by the table of the version the env states, and refuses one newer
//!   than its own.
//!
//! A part's path is its body part (`left_arm` is `left/arm/`), then its
//! kind's canonical tail. A state read in simulation only sits under
//! [`PRIVILEGED`].

use rlmesh_adapters::v1::roles::{core, manipulation};

/// Each camera role and the path tail of its `camera` part.
pub const CAMERAS: [(&str, &str); 3] = [
    (core::IMAGE_PRIMARY, "scene/cam"),
    (core::IMAGE_SECONDARY, "scene/cam_side"),
    (manipulation::IMAGE_WRIST, "wrist/cam"),
];

/// The instruction role and the path of its `text` part.
pub const INSTRUCTION: (&str, &str) = (core::INSTRUCTION, "task");

/// Joint torques: no blessed role names them, as a reading or a command.
pub const JOINT_TORQUE: &str = "x/joint_torque";

/// The path tail of an arm's `joints` part.
pub const ARM: &str = "arm";

/// Each `joints` field and the state role it carries.
pub const JOINT_FIELDS: [(&str, &str); 3] = [
    ("pos", core::JOINT_POS),
    ("vel", core::JOINT_VEL),
    ("effort", JOINT_TORQUE),
];

/// Each `joints` command mode and the action role it takes.
pub const JOINT_COMMANDS: [(&str, &str); 3] = [
    ("position", core::ACTION_JOINT_POS),
    ("velocity", core::ACTION_JOINT_VEL),
    ("torque", JOINT_TORQUE),
];

/// The gripper state role, read from the `pos` field of a `gripper` part or of
/// a two-finger `joints` part at [`FINGERS`].
pub const GRIPPER_STATE: &str = manipulation::GRIPPER_POS;

/// The path tail of a `gripper` part.
pub const GRIPPER: &str = "gripper";

/// The path tail of a two-finger gripper's `joints` part.
pub const FINGERS: &str = "gripper/fingers";

/// The gripper command role, of a `gripper` part commanded by position.
pub const GRIPPER_COMMAND: &str = manipulation::ACTION_GRIPPER;

/// The wrench role and the path tail of its `wrench` part.
pub const WRENCH: (&str, &str) = (manipulation::EEF_WRENCH, "wrist/ft");

/// Each `pose` command mode and the position and rotation roles it takes.
pub const POSE_COMMANDS: [(&str, &str, &str); 2] = [
    (
        "absolute",
        manipulation::ACTION_EEF_POS,
        manipulation::ACTION_EEF_ROT,
    ),
    (
        "delta",
        manipulation::ACTION_DELTA_POS,
        manipulation::ACTION_DELTA_ROT,
    ),
];

/// The leading segment of a part that holds simulator truth.
pub const PRIVILEGED: &str = "sim";

/// The provenance of a part under [`PRIVILEGED`].
pub const PRIVILEGED_PROVENANCE: &str = "privileged";
