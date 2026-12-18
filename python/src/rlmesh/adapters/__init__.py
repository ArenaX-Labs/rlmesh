"""Generalized env-to-model adapters.

Instead of writing one bespoke adapter per environment/model pair,
environments *tag* their observation and action spaces once with
:class:`EnvTags`, models describe their expected inputs and outputs
once with :class:`ModelSpec`, and :func:`resolve` derives the concrete
preprocessing/postprocessing for any pair by matching semantic roles::

    env tags ──┐                              ┌── model spec
    (roles +   │   resolve() matches by role  │   (full payload +
     a few     ├───────────────► Adapter ◄────┤    action layout)
     facts)    │   widths/dtypes from spaces  │
    obs/action │                              │
      spaces ──┘                              └── transform_obs / transform_action

::

    import rlmesh.adapters as adapt

    adapter = adapt.resolve(tags, obs_space, action_space, model_spec)
    payload = adapter.transform_obs(raw_obs)  # env obs -> model input
    action = adapter.transform_action(output)  # model output -> env action

    model = rlmesh.numpy.Model(adapter.wrap_predict(predict_fn))

An environment only *tags* (roles plus the few facts spaces cannot carry:
image layout, rotation encoding, an explicit range); keys, widths, dtypes and
bounds are read from the gymnasium spaces. A model *fully specifies* its
payload.

Tags travel through contract metadata so an adapter can be resolved
from a handshake alone: :func:`tag` publishes them under
:data:`ENV_METADATA_KEY`, and :func:`resolve_from_contract` recovers them
from a remote env's contract. A remotely published model spec must be fully
declarative; custom inputs holding in-process callables are local-only.

Transformations are interpreted from declarative spec data; no code is ever
evaluated from a spec. Bespoke feature engineering plugs in through
:class:`Custom` -- ``Custom(transform=…)`` for an in-process callable, or
``Custom(entrypoint=…)`` for an explicitly trusted ``module:callable``
entrypoint. When a pairing needs logic specs cannot
express (e.g. control-space conversion requiring a kinematic model),
subclass :class:`AdapterBase` to provide a fully custom adapter that is
interchangeable with resolved ones.

:func:`convert_rotation` converts rotations between these encodings on NumPy
arrays, with the same code the adapters use. An environment that tracks its own
pose uses it to compose and report orientations without another library.

Resolution and plan application run in the native ``rlmesh-adapters`` core;
this package holds spec construction and serialization, entrypoint trust
gating, custom callables, and the custom-adapter base class.

Direct adapter calls use the NumPy backend (install ``rlmesh[numpy]``).
Model runtime paths use the active RLMesh backend. Encoded image bytes
(PNG/JPEG) in observations are decoded natively -- no Pillow.
"""

from .._rlmesh import Advisory
from .adapter import Adapter, AdapterBase
from .constants import (
    ACTION_DELTA_POS,
    ACTION_DELTA_ROT,
    ACTION_EEF_POS,
    ACTION_EEF_ROT,
    ACTION_GRIPPER,
    ACTION_JOINT_POS,
    ACTION_JOINT_VEL,
    BASE,
    BASE_ANG_VEL,
    BASE_ROT,
    COMMAND_BASE_VEL,
    EEF_POS,
    EEF_ROT,
    EEF_WRENCH,
    ENV_BRANCH_METADATA_KEY,
    ENV_METADATA_KEY,
    GRIPPER_POS,
    HEAD,
    IMAGE_PRIMARY,
    IMAGE_SECONDARY,
    IMAGE_WRIST,
    INSTRUCTION,
    JOINT_POS,
    JOINT_VEL,
    LEFT_ARM,
    LEFT_LEG,
    MODEL_METADATA_KEY,
    PARTS,
    RIGHT_ARM,
    RIGHT_LEG,
    TORSO,
)
from .resolver import AdapterResolutionError, resolve, resolve_from_contract
from .rotations import RotationForm, convert_rotation
from .specs import (
    CHANNEL_ORDERS,
    CROP_MODES,
    IMAGE_LAYOUTS,
    RESAMPLES,
    ROTATION_DIMS,
    Action,
    Actuator,
    ChannelOrder,
    Concat,
    ConcatPart,
    Constant,
    CropMode,
    Custom,
    CustomEncoding,
    EnvTags,
    Field,
    FitMode,
    Frame,
    Image,
    ImageLayout,
    ImageTag,
    InputNode,
    ModelLeaf,
    ModelSpec,
    ObservationRoles,
    ObsLeaf,
    ObsNode,
    ObsTransform,
    Polarity,
    Previous,
    Provenance,
    Reference,
    Resample,
    Rotation,
    RotationEncoding,
    RotationTransform,
    Split,
    StackPad,
    StackSpec,
    State,
    StateTag,
    Text,
    TextTag,
    Timing,
)
from .tag import tag

__all__ = [
    "ACTION_DELTA_POS",
    "ACTION_DELTA_ROT",
    "ACTION_EEF_POS",
    "ACTION_EEF_ROT",
    "ACTION_GRIPPER",
    "ACTION_JOINT_POS",
    "ACTION_JOINT_VEL",
    "BASE",
    "BASE_ANG_VEL",
    "BASE_ROT",
    "CHANNEL_ORDERS",
    "COMMAND_BASE_VEL",
    "CROP_MODES",
    "EEF_POS",
    "EEF_ROT",
    "EEF_WRENCH",
    "ENV_BRANCH_METADATA_KEY",
    "ENV_METADATA_KEY",
    "GRIPPER_POS",
    "HEAD",
    "IMAGE_LAYOUTS",
    "IMAGE_PRIMARY",
    "IMAGE_SECONDARY",
    "IMAGE_WRIST",
    "INSTRUCTION",
    "JOINT_POS",
    "JOINT_VEL",
    "LEFT_ARM",
    "LEFT_LEG",
    "MODEL_METADATA_KEY",
    "PARTS",
    "RESAMPLES",
    "RIGHT_ARM",
    "RIGHT_LEG",
    "ROTATION_DIMS",
    "TORSO",
    "Action",
    "Actuator",
    "Adapter",
    "AdapterBase",
    "AdapterResolutionError",
    "Advisory",
    "ChannelOrder",
    "Concat",
    "ConcatPart",
    "Constant",
    "CropMode",
    "Custom",
    "CustomEncoding",
    "EnvTags",
    "Field",
    "FitMode",
    "Frame",
    "Image",
    "ImageLayout",
    "ImageTag",
    "InputNode",
    "ModelLeaf",
    "ModelSpec",
    "ObsLeaf",
    "ObsNode",
    "ObsTransform",
    "ObservationRoles",
    "Polarity",
    "Previous",
    "Provenance",
    "Reference",
    "Resample",
    "Rotation",
    "RotationEncoding",
    "RotationForm",
    "RotationTransform",
    "Split",
    "StackPad",
    "StackSpec",
    "State",
    "StateTag",
    "Text",
    "TextTag",
    "Timing",
    "convert_rotation",
    "resolve",
    "resolve_from_contract",
    "tag",
]
