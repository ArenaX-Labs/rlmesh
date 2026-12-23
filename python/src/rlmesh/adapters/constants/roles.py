"""The registered roles, by which env features are matched to model inputs.

The strings are wire format: a released one is never renamed.

A role is ``<kind>/<name>``, and the kinds are closed: ``image/``, ``proprio/``,
``text/``, ``action/`` and ``command/``. A role not listed here still resolves
when the env and the model spell it the same, with an advisory. Put a
deliberately non-standard one under ``x/`` (such as ``x/target_pos``), which
draws none.

A role that repeats on a body carries a ``part`` (see :mod:`.parts`): a second
arm is ``EEF_POS`` under ``part=RIGHT_ARM``. Projected gravity is no role but the
``gravity_xyz`` encoding of ``BASE_ROT``, and the base's linear velocity is left
out because a real robot has only an estimate of it.
"""

from ..._rlmesh import (
    ACTION_DELTA_POS,
    ACTION_DELTA_ROT,
    ACTION_EEF_POS,
    ACTION_EEF_ROT,
    ACTION_GRIPPER,
    ACTION_JOINT_POS,
    ACTION_JOINT_VEL,
    BASE_ANG_VEL,
    BASE_ROT,
    COMMAND_BASE_VEL,
    EEF_POS,
    EEF_ROT,
    EEF_WRENCH,
    GRIPPER_POS,
    IMAGE_PRIMARY,
    IMAGE_SECONDARY,
    IMAGE_WRIST,
    INSTRUCTION,
    JOINT_POS,
    JOINT_VEL,
)

__all__ = [
    "ACTION_DELTA_POS",
    "ACTION_DELTA_ROT",
    "ACTION_EEF_POS",
    "ACTION_EEF_ROT",
    "ACTION_GRIPPER",
    "ACTION_JOINT_POS",
    "ACTION_JOINT_VEL",
    "BASE_ANG_VEL",
    "BASE_ROT",
    "COMMAND_BASE_VEL",
    "EEF_POS",
    "EEF_ROT",
    "EEF_WRENCH",
    "GRIPPER_POS",
    "IMAGE_PRIMARY",
    "IMAGE_SECONDARY",
    "IMAGE_WRIST",
    "INSTRUCTION",
    "JOINT_POS",
    "JOINT_VEL",
]
