//! Which robot part each v1 role lives on: the one table a Gym env's tags
//! become parts by ([`GymMap`](super::GymMap)) and a robot's parts become
//! tags by ([`robot_env`](super::robot_env)).
//!
//! This table and [`map`](super::map) are part of the pair's wire: a driver rebuilds an env's
//! parts from its spaces and tags, and refuses any difference. Together they are the table of
//! `spec_version` 1, and `tests/vectors/gym_parts.txt` in `rlmesh-protocol` pins it.
//!
//! - The table of `spec_version` 1 never changes. A new role or kind goes into a new version,
//!   and the code of version 1 stays.
//! - An env describes itself by a newer table only to a driver whose hello lists the feature
//!   that names it, and by version 1 to every other.
//! - A driver reads an env by the table of the version the env states, and refuses one newer
//!   than its own.
//!
//! A part's path is its body part (`left_arm` is `left/arm/`), then its
//! kind's canonical tail. A state read in simulation only sits under
//! [`PRIVILEGED`].
//!
//! # Parts to roles
//!
//! [`OBSERVED`] and [`COMMANDED`] are the specification of how a robot's
//! parts become the tags a model's spec binds against. Each row names a kind,
//! where its part sits, the fields or command mode it reads and the role they
//! carry:
//!
//! | Kind | At | Reads | Role |
//! |---|---|---|---|
//! | `camera` | `…/scene/cam` | `image` | `image/primary` |
//! | `camera` | `…/scene/cam_side` | `image` | `image/secondary` |
//! | `camera` | `…/wrist/cam` | `image` | `image/wrist` |
//! | `text` | `task` | `text` | `text/instruction` |
//! | `joints` | `…/gripper/fingers` | `pos` | `proprio/gripper` |
//! | `joints` | any, tail `arm` | `pos`, `vel`, `effort` | `proprio/joint_pos`, `proprio/joint_vel`, `x/joint_torque` |
//! | `gripper` | any, tail `gripper` | `pos` | `proprio/gripper` |
//! | `wrench` | any, tail `wrist/ft` | `force` then `torque`, one vector | `proprio/eef_wrench` |
//! | `pose` | any, tail `tcp` | `pos`, `rot` | `proprio/eef_pos`, `proprio/eef_rot` |
//! | `imu` | any, tail `imu` | `ang_vel` | `proprio/base_ang_vel` |
//! | `imu` | any, tail `imu` | `orientation` | `proprio/base_rot` |
//! | `imu` | any, tail `imu` | `gravity`, when it publishes no `orientation` | `proprio/base_rot` as `gravity_xyz` |
//! | `velocity` | any, tail `twist` | `angular`, when spatial (3 wide) | `proprio/base_ang_vel` |
//! | `joints` | any, tail `arm` | command `position`, `velocity`, `torque` | `action/joint_pos`, `action/joint_vel`, `x/joint_torque` |
//! | `gripper` | any, tail `gripper` | command `position` | `action/gripper` |
//! | `pose` | any, tail `tcp` | command `absolute` | `action/eef_pos`, `action/eef_rot` |
//! | `pose` | any, tail `tcp` | command `delta` | `action/delta_eef_pos`, `action/delta_eef_rot` |
//!
//! - A row at a tail or an exact path is more specific than a row at any
//!   path: when one fits a part, the rows at any path for its kind do not
//!   apply to it.
//! - A part under [`PRIVILEGED`] takes only state rows, with the provenance
//!   [`PRIVILEGED_PROVENANCE`].
//! - The body part is the path without its tail (`left/arm/tcp` is
//!   `left_arm`); a path that does not end in the tail names it whole.
//! - A framed role carries the part's `frame` when it is one of the v1
//!   frames; a rotation carries its field's encoding.
//! - When two or more parts give one role (with one provenance), each of
//!   their leaves names a part, so a model's spec that names none is refused
//!   and its `part=` picks one: their body parts when those all differ, else
//!   their paths.
//! - An absolute pose command needs a v1 frame, and a pose command whose
//!   fields are not `pos [3]` and a known `rot` gets no role.
//! - Any other float command takes the escape role `x/{kind}`, `/` as `_`.
//! - Every other part, and every other field, gives no role: a model reads
//!   it through a custom adapter.

use rlmesh_adapters::v1::roles::{body, core, manipulation};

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

/// The path tail of an end effector's `pose` part.
pub const TCP: &str = "tcp";

/// The path tail of an `imu` part.
pub const IMU: &str = "imu";

/// The path tail of a base's `velocity` part.
pub const TWIST: &str = "twist";

/// The leading segment of a part that holds simulator truth.
pub const PRIVILEGED: &str = "sim";

/// The provenance of a part under [`PRIVILEGED`].
pub const PRIVILEGED_PROVENANCE: &str = "privileged";

/// Where a row's part sits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum At {
    /// At any path. A path ending in the tail drops it to name the body part;
    /// any other path names it whole.
    Any(&'static str),
    /// Only at a path ending in the tail; what precedes it names the body
    /// part.
    Tail(&'static str),
    /// Only at exactly this path; it names no body part.
    Exact(&'static str),
}

/// The v1 leaf a row gives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Leaf {
    /// An image.
    Image,
    /// A text.
    Text,
    /// A state vector.
    State,
}

/// The rotation encoding a row's leaf declares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rotation {
    /// None: the role is no rotation.
    None,
    /// The encoding of the field it reads.
    Field,
    /// This encoding.
    Named(&'static str),
}

/// One way a part's published fields carry a role.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Observed {
    /// The part's kind.
    pub kind: &'static str,
    /// Where the part sits.
    pub at: At,
    /// The fields it reads: one, or several read in order as one vector.
    pub fields: &'static [&'static str],
    /// The role they carry.
    pub role: &'static str,
    /// The leaf they give.
    pub leaf: Leaf,
    /// The element count the fields must have, when the role fixes it.
    pub width: Option<u32>,
    /// A field whose presence on the part turns the row off.
    pub unless: Option<&'static str>,
    /// The rotation encoding the leaf declares.
    pub rotation: Rotation,
    /// Whether the leaf carries the part's frame.
    pub framed: bool,
    /// Whether the leaf carries the part's element names as labels.
    pub labels: bool,
}

impl Observed {
    const fn state(
        kind: &'static str,
        at: At,
        fields: &'static [&'static str],
        role: &'static str,
    ) -> Self {
        Self {
            kind,
            at,
            fields,
            role,
            leaf: Leaf::State,
            width: None,
            unless: None,
            rotation: Rotation::None,
            framed: false,
            labels: false,
        }
    }

    const fn framed(mut self) -> Self {
        self.framed = true;
        self
    }

    const fn labelled(mut self) -> Self {
        self.labels = true;
        self
    }
}

/// One way a part's command carries roles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Commanded {
    /// The part's kind.
    pub kind: &'static str,
    /// Where the part sits.
    pub at: At,
    /// The command mode.
    pub mode: &'static str,
    /// The roles its fields take: one for the whole command, or a position
    /// and a rotation role for `pos` and `rot`.
    pub roles: &'static [&'static str],
}

/// Every row by which a part's published fields carry a role.
pub const OBSERVED: &[Observed] = &[
    Observed {
        leaf: Leaf::Image,
        ..Observed::state("camera", At::Tail(CAMERAS[0].1), &["image"], CAMERAS[0].0)
    },
    Observed {
        leaf: Leaf::Image,
        ..Observed::state("camera", At::Tail(CAMERAS[1].1), &["image"], CAMERAS[1].0)
    },
    Observed {
        leaf: Leaf::Image,
        ..Observed::state("camera", At::Tail(CAMERAS[2].1), &["image"], CAMERAS[2].0)
    },
    Observed {
        leaf: Leaf::Text,
        ..Observed::state("text", At::Exact(INSTRUCTION.1), &["text"], INSTRUCTION.0)
    },
    Observed::state("joints", At::Tail(FINGERS), &["pos"], GRIPPER_STATE),
    Observed::state("joints", At::Any(ARM), &["pos"], JOINT_FIELDS[0].1).labelled(),
    Observed::state("joints", At::Any(ARM), &["vel"], JOINT_FIELDS[1].1).labelled(),
    Observed::state("joints", At::Any(ARM), &["effort"], JOINT_FIELDS[2].1).labelled(),
    Observed::state("gripper", At::Any(GRIPPER), &["pos"], GRIPPER_STATE),
    Observed {
        width: Some(6),
        ..Observed::state("wrench", At::Any(WRENCH.1), &["force", "torque"], WRENCH.0).framed()
    },
    Observed::state("pose", At::Any(TCP), &["pos"], manipulation::EEF_POS).framed(),
    Observed {
        rotation: Rotation::Field,
        ..Observed::state("pose", At::Any(TCP), &["rot"], manipulation::EEF_ROT).framed()
    },
    Observed::state("imu", At::Any(IMU), &["ang_vel"], body::BASE_ANG_VEL).framed(),
    Observed {
        rotation: Rotation::Field,
        ..Observed::state("imu", At::Any(IMU), &["orientation"], body::BASE_ROT).framed()
    },
    Observed {
        rotation: Rotation::Named("gravity_xyz"),
        unless: Some("orientation"),
        ..Observed::state("imu", At::Any(IMU), &["gravity"], body::BASE_ROT).framed()
    },
    Observed {
        width: Some(3),
        ..Observed::state("velocity", At::Any(TWIST), &["angular"], body::BASE_ANG_VEL).framed()
    },
];

/// Every row by which a part's command carries roles.
pub const COMMANDED: &[Commanded] = &[
    Commanded {
        kind: "joints",
        at: At::Any(ARM),
        mode: JOINT_COMMANDS[0].0,
        roles: &[JOINT_COMMANDS[0].1],
    },
    Commanded {
        kind: "joints",
        at: At::Any(ARM),
        mode: JOINT_COMMANDS[1].0,
        roles: &[JOINT_COMMANDS[1].1],
    },
    Commanded {
        kind: "joints",
        at: At::Any(ARM),
        mode: JOINT_COMMANDS[2].0,
        roles: &[JOINT_COMMANDS[2].1],
    },
    Commanded {
        kind: "gripper",
        at: At::Any(GRIPPER),
        mode: "position",
        roles: &[GRIPPER_COMMAND],
    },
    Commanded {
        kind: "pose",
        at: At::Any(TCP),
        mode: POSE_COMMANDS[0].0,
        roles: &[POSE_COMMANDS[0].1, POSE_COMMANDS[0].2],
    },
    Commanded {
        kind: "pose",
        at: At::Any(TCP),
        mode: POSE_COMMANDS[1].0,
        roles: &[POSE_COMMANDS[1].1, POSE_COMMANDS[1].2],
    },
];
