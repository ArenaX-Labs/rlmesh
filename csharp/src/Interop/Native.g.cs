using System;
using System.CodeDom.Compiler;
using System.Diagnostics;
using System.Runtime.InteropServices;

[assembly: GeneratedCode("ClangSharp", "21.1.8.4")]

namespace RLMesh.Interop
{
    [NativeTypeName("unsigned int")]
    internal enum RLMeshStatus : uint
    {
        RLMESH_OK = 0,
        RLMESH_ERR_INVALID_ARGUMENT = 1,
        RLMESH_ERR_ENVIRONMENT = 3,
        RLMESH_ERR_MODEL = 4,
        RLMESH_ERR_CONNECTION = 5,
        RLMESH_ERR_TIMEOUT = 6,
        RLMESH_ERR_PANIC = 7,
        RLMESH_ERR_CANCELLED = 8,
        RLMESH_ERR_PROTOCOL = 9,
        RLMESH_ERR_TYPE = 10,
        RLMESH_ERR_RUNTIME = 11,
        RLMESH_ERR_OS = 12,
        RLMESH_ERR_INTERNAL = 99,
    }

    [NativeTypeName("unsigned int")]
    internal enum RLMeshErrorClass : uint
    {
        RLMESH_ERROR_CLASS_INVALID = 0,
        RLMESH_ERROR_CLASS_RLMESH_EXCEPTION = 1,
        RLMESH_ERROR_CLASS_PROTOCOL_EXCEPTION = 2,
        RLMESH_ERROR_CLASS_ENVIRONMENT_EXCEPTION = 3,
        RLMESH_ERROR_CLASS_RECOVERABLE_ENVIRONMENT_EXCEPTION = 4,
        RLMESH_ERROR_CLASS_MODEL_EXCEPTION = 5,
        RLMESH_ERROR_CLASS_VALUE_ERROR = 6,
        RLMESH_ERROR_CLASS_ADAPTER_RESOLUTION_ERROR = 7,
        RLMESH_ERROR_CLASS_TYPE_ERROR = 8,
        RLMESH_ERROR_CLASS_RUNTIME_ERROR = 9,
        RLMESH_ERROR_CLASS_OS_ERROR = 10,
        RLMESH_ERROR_CLASS_CONNECTION_ERROR = 11,
        RLMESH_ERROR_CLASS_TIMEOUT_ERROR = 12,
        RLMESH_ERROR_CLASS_KEYBOARD_INTERRUPT = 13,
    }

    [NativeTypeName("unsigned int")]
    internal enum RLMeshBuildSource : uint
    {
        RLMESH_BUILD_SOURCE_INVALID = 0,
        RLMESH_BUILD_SOURCE_RELEASE = 1,
        RLMESH_BUILD_SOURCE_PACKAGE = 2,
        RLMESH_BUILD_SOURCE_GIT = 3,
    }

    internal unsafe partial struct RLMeshBuildInfo
    {
        [NativeTypeName("size_t")]
        public UIntPtr struct_size;

        [NativeTypeName("const char *")]
        public sbyte* version;

        [NativeTypeName("const char *")]
        public sbyte* protocol_generation;

        [NativeTypeName("const char *")]
        public sbyte* workflow_edition;

        public RLMeshBuildSource build_source;

        [NativeTypeName("uint32_t")]
        public uint session_wire_revision;

        [NativeTypeName("const char *")]
        public sbyte* git;
    }

    [NativeTypeName("unsigned int")]
    internal enum RLMeshWarningCategory : uint
    {
        RLMESH_WARNING_CATEGORY_INVALID = 0,
        RLMESH_WARNING_CATEGORY_USER_WARNING = 1,
        RLMESH_WARNING_CATEGORY_RUNTIME_WARNING = 2,
        RLMESH_WARNING_CATEGORY_WORKFLOW_EDITION_WARNING = 3,
    }

    [NativeTypeName("unsigned int")]
    internal enum RLMeshDType : uint
    {
        RLMESH_DTYPE_INVALID = 0,
        RLMESH_DTYPE_BOOL = 1,
        RLMESH_DTYPE_UINT8 = 2,
        RLMESH_DTYPE_UINT16 = 3,
        RLMESH_DTYPE_UINT32 = 4,
        RLMESH_DTYPE_UINT64 = 5,
        RLMESH_DTYPE_INT8 = 6,
        RLMESH_DTYPE_INT16 = 7,
        RLMESH_DTYPE_INT32 = 8,
        RLMESH_DTYPE_INT64 = 9,
        RLMESH_DTYPE_FLOAT16 = 10,
        RLMESH_DTYPE_FLOAT32 = 11,
        RLMESH_DTYPE_FLOAT64 = 12,
        RLMESH_DTYPE_OTHER = 1000,
    }

    internal unsafe partial struct RLMeshStr
    {
        [NativeTypeName("const char *")]
        public sbyte* data;

        [NativeTypeName("size_t")]
        public UIntPtr len;
    }

    internal partial struct RLMeshTensor
    {
    }

    internal partial struct RLMeshValue
    {
    }

    [NativeTypeName("unsigned int")]
    internal enum RLMeshValueKind : uint
    {
        RLMESH_VALUE_INVALID = 0,
        RLMESH_VALUE_NONE = 1,
        RLMESH_VALUE_BOOL = 2,
        RLMESH_VALUE_INT = 3,
        RLMESH_VALUE_FLOAT = 4,
        RLMESH_VALUE_TEXT = 5,
        RLMESH_VALUE_BYTES = 6,
        RLMESH_VALUE_TENSOR = 7,
        RLMESH_VALUE_LIST = 8,
        RLMESH_VALUE_TUPLE = 9,
        RLMESH_VALUE_DICT = 10,
    }

    internal partial struct RLMeshSpaceSpec
    {
    }

    internal unsafe partial struct RLMeshBytes
    {
        [NativeTypeName("uint8_t *")]
        public byte* data;

        [NativeTypeName("size_t")]
        public UIntPtr len;

        [NativeTypeName("size_t")]
        public UIntPtr cap;
    }

    [NativeTypeName("unsigned int")]
    internal enum RLMeshBoundType : uint
    {
        RLMESH_BOUND_TYPE_INVALID = 0,
        RLMESH_BOUND_TYPE_BOOL = 1,
        RLMESH_BOUND_TYPE_INT = 2,
        RLMESH_BOUND_TYPE_UINT = 3,
        RLMESH_BOUND_TYPE_FLOAT = 4,
    }

    internal partial struct RLMeshBound
    {
        public RLMeshBoundType type_;

        [NativeTypeName("__AnonymousRecord_rlmesh_L857_C3")]
        public _value_e__Union value;

        [StructLayout(LayoutKind.Explicit)]
        internal partial struct _value_e__Union
        {
            [FieldOffset(0)]
            [NativeTypeName("_Bool")]
            public byte b;

            [FieldOffset(0)]
            [NativeTypeName("int64_t")]
            public long i;

            [FieldOffset(0)]
            [NativeTypeName("uint64_t")]
            public ulong u;

            [FieldOffset(0)]
            public double f;
        }
    }

    internal partial struct RLMeshSpace
    {
    }

    internal partial struct RLMeshBoxOptions
    {
        [NativeTypeName("size_t")]
        public UIntPtr struct_size;

        public RLMeshDType dtype;

        [NativeTypeName("uint32_t")]
        public uint _reserved;
    }

    internal partial struct RLMeshDiscreteOptions
    {
        [NativeTypeName("size_t")]
        public UIntPtr struct_size;

        [NativeTypeName("int64_t")]
        public long start;

        public RLMeshDType dtype;

        [NativeTypeName("uint32_t")]
        public uint _reserved;
    }

    internal partial struct RLMeshEnv
    {
    }

    internal partial struct RLMeshEnvTags
    {
    }

    internal partial struct RLMeshTagOptions
    {
        [NativeTypeName("size_t")]
        public UIntPtr struct_size;

        [NativeTypeName("_Bool")]
        public byte validate;

        [NativeTypeName("uint8_t")]
        public byte _reserved0;

        [NativeTypeName("uint16_t")]
        public ushort _reserved1;

        [NativeTypeName("uint32_t")]
        public uint _reserved2;
    }

    [NativeTypeName("unsigned int")]
    internal enum RLMeshRotationEncoding : uint
    {
        RLMESH_ROTATION_UNSET = 0,
        RLMESH_ROTATION_QUAT_XYZW = 1,
        RLMESH_ROTATION_QUAT_WXYZ = 2,
        RLMESH_ROTATION_AXIS_ANGLE = 3,
        RLMESH_ROTATION_ROT6D = 4,
        RLMESH_ROTATION_ROT6D_ROWMAJOR = 5,
        RLMESH_ROTATION_EULER_XYZ = 6,
        RLMESH_ROTATION_GRAVITY_XYZ = 7,
    }

    [NativeTypeName("unsigned int")]
    internal enum RLMeshFrame : uint
    {
        RLMESH_FRAME_UNSET = 0,
        RLMESH_FRAME_WORLD = 1,
        RLMESH_FRAME_ROBOT_BASE = 2,
        RLMESH_FRAME_TOOL = 3,
    }

    [NativeTypeName("unsigned int")]
    internal enum RLMeshReference : uint
    {
        RLMESH_REFERENCE_UNSET = 0,
        RLMESH_REFERENCE_CURRENT = 1,
        RLMESH_REFERENCE_TARGET = 2,
    }

    [NativeTypeName("unsigned int")]
    internal enum RLMeshProvenance : uint
    {
        RLMESH_PROVENANCE_UNSET = 0,
        RLMESH_PROVENANCE_SENSED = 1,
        RLMESH_PROVENANCE_ESTIMATED = 2,
        RLMESH_PROVENANCE_PRIVILEGED = 3,
    }

    [NativeTypeName("unsigned int")]
    internal enum RLMeshPolarity : uint
    {
        RLMESH_POLARITY_UNSET = 0,
        RLMESH_POLARITY_OPEN = 1,
        RLMESH_POLARITY_CLOSE = 2,
    }

    [NativeTypeName("unsigned int")]
    internal enum RLMeshImageLayout : uint
    {
        RLMESH_LAYOUT_UNSET = 0,
        RLMESH_LAYOUT_HWC = 1,
        RLMESH_LAYOUT_CHW = 2,
    }

    internal unsafe partial struct RLMeshCustomEncoding
    {
        public RLMeshRotationEncoding @base;

        [NativeTypeName("const char *")]
        public sbyte* name;

        [NativeTypeName("const char *")]
        public sbyte* from_base;

        [NativeTypeName("const char *")]
        public sbyte* to_base;
    }

    internal unsafe partial struct RLMeshImageTag
    {
        [NativeTypeName("size_t")]
        public UIntPtr struct_size;

        [NativeTypeName("const char *")]
        public sbyte* role;

        [NativeTypeName("const char *")]
        public sbyte* part;

        public RLMeshImageLayout layout;

        [NativeTypeName("_Bool")]
        public byte upside_down;

        [NativeTypeName("const char *")]
        public sbyte* extra;
    }

    internal unsafe partial struct RLMeshStateTag
    {
        [NativeTypeName("size_t")]
        public UIntPtr struct_size;

        [NativeTypeName("const char *")]
        public sbyte* role;

        public RLMeshRotationEncoding encoding;

        public RLMeshFrame frame;

        [NativeTypeName("const double *")]
        public double* range;

        [NativeTypeName("const char *")]
        public sbyte* part;

        public RLMeshProvenance provenance;

        public RLMeshPolarity polarity;

        public double unit;

        [NativeTypeName("const char *const *")]
        public sbyte** labels;

        [NativeTypeName("size_t")]
        public UIntPtr labels_len;

        [NativeTypeName("const char *")]
        public sbyte* extra;
    }

    internal unsafe partial struct RLMeshField
    {
        [NativeTypeName("size_t")]
        public UIntPtr struct_size;

        [NativeTypeName("const char *")]
        public sbyte* role;

        [NativeTypeName("uint32_t")]
        public uint dim;

        public RLMeshRotationEncoding encoding;

        public RLMeshFrame frame;

        [NativeTypeName("const double *")]
        public double* range;

        [NativeTypeName("const char *")]
        public sbyte* part;

        public RLMeshProvenance provenance;

        public RLMeshPolarity polarity;

        public double unit;

        [NativeTypeName("const char *const *")]
        public sbyte** labels;

        [NativeTypeName("size_t")]
        public UIntPtr labels_len;

        [NativeTypeName("const char *")]
        public sbyte* extra;
    }

    internal unsafe partial struct RLMeshSplit
    {
        [NativeTypeName("size_t")]
        public UIntPtr struct_size;

        [NativeTypeName("const RLMeshField *const *")]
        public RLMeshField** fields;

        [NativeTypeName("const char *")]
        public sbyte* extra;
    }

    internal unsafe partial struct RLMeshTextTag
    {
        [NativeTypeName("size_t")]
        public UIntPtr struct_size;

        [NativeTypeName("const char *")]
        public sbyte* role;

        [NativeTypeName("const char *")]
        public sbyte* extra;
    }

    internal unsafe partial struct RLMeshActuator
    {
        [NativeTypeName("size_t")]
        public UIntPtr struct_size;

        [NativeTypeName("const char *")]
        public sbyte* role;

        [NativeTypeName("uint32_t")]
        public uint dim;

        public RLMeshRotationEncoding encoding;

        public RLMeshFrame frame;

        [NativeTypeName("const double *")]
        public double* range;

        [NativeTypeName("const char *")]
        public sbyte* part;

        public RLMeshReference reference;

        public RLMeshPolarity polarity;

        public double unit;

        [NativeTypeName("_Bool")]
        public byte binary;

        [NativeTypeName("_Bool")]
        public byte invert;

        [NativeTypeName("_Bool")]
        public byte clip;

        [NativeTypeName("_Bool")]
        public byte optional;

        public double fill;

        [NativeTypeName("const double *")]
        public double* threshold;

        [NativeTypeName("const double *")]
        public double* scale;

        [NativeTypeName("const double *")]
        public double* offset;

        [NativeTypeName("const double *")]
        public double* axis_scale;

        [NativeTypeName("size_t")]
        public UIntPtr axis_scale_len;

        [NativeTypeName("const double *")]
        public double* axis_offset;

        [NativeTypeName("size_t")]
        public UIntPtr axis_offset_len;

        [NativeTypeName("const char *const *")]
        public sbyte** labels;

        [NativeTypeName("size_t")]
        public UIntPtr labels_len;

        [NativeTypeName("const RLMeshCustomEncoding *")]
        public RLMeshCustomEncoding* custom_encoding;

        [NativeTypeName("const char *")]
        public sbyte* extra;
    }

    [NativeTypeName("unsigned int")]
    internal enum RLMeshNodeKind : uint
    {
        RLMESH_NODE_INVALID = 0,
        RLMESH_NODE_DICT = 1,
        RLMESH_NODE_TUPLE = 2,
        RLMESH_NODE_IMAGE_TAG = 3,
        RLMESH_NODE_STATE_TAG = 4,
        RLMESH_NODE_SPLIT = 5,
        RLMESH_NODE_TEXT_TAG = 6,
        RLMESH_NODE_IMAGE = 7,
        RLMESH_NODE_STATE = 8,
        RLMESH_NODE_TEXT = 9,
        RLMESH_NODE_CUSTOM = 10,
    }

    internal unsafe partial struct RLMeshNode
    {
        public RLMeshNodeKind kind;

        [NativeTypeName("const void *")]
        public void* value;
    }

    internal unsafe partial struct RLMeshNodeEntry
    {
        [NativeTypeName("const char *")]
        public sbyte* key;

        public RLMeshNode node;
    }

    internal unsafe partial struct RLMeshEnvTagsDesc
    {
        [NativeTypeName("size_t")]
        public UIntPtr struct_size;

        public RLMeshNode observation;

        [NativeTypeName("const RLMeshActuator *const *")]
        public RLMeshActuator** action;

        [NativeTypeName("const double *")]
        public double* clip;
    }

    internal partial struct RLMeshEnvServer
    {
    }

    [NativeTypeName("unsigned int")]
    internal enum RLMeshProtection : uint
    {
        RLMESH_PROTECTION_INVALID = 0,
        RLMESH_PROTECTION_INTEGRITY = 1,
        RLMESH_PROTECTION_ENCRYPTED = 2,
    }

    internal unsafe partial struct RLMeshServeOptions
    {
        [NativeTypeName("size_t")]
        public UIntPtr struct_size;

        public double close_timeout_seconds;

        [NativeTypeName("const char *const *")]
        public sbyte** suites;

        [NativeTypeName("size_t")]
        public UIntPtr suites_len;

        public RLMeshProtection protection;

        [NativeTypeName("_Bool")]
        public byte has_close_timeout_seconds;

        [NativeTypeName("_Bool")]
        public byte has_protection;

        [NativeTypeName("_Bool")]
        public byte post_quantum_integrity;

        [NativeTypeName("uint8_t[1]")]
        public fixed byte _reserved[1];
    }

    internal unsafe partial struct RLMeshExtEnvServerOptions
    {
        [NativeTypeName("size_t")]
        public UIntPtr struct_size;

        [NativeTypeName("const char *")]
        public sbyte* host_runtime_json;

        [NativeTypeName("_Bool")]
        public byte publish_describe;

        [NativeTypeName("uint8_t[7]")]
        public fixed byte _reserved[7];
    }

    internal unsafe partial struct RLMeshEnvServerOptions
    {
        [NativeTypeName("size_t")]
        public UIntPtr struct_size;

        [NativeTypeName("const char *")]
        public sbyte* address;

        [NativeTypeName("const RLMeshServeOptions *")]
        public RLMeshServeOptions* options;

        [NativeTypeName("const RLMeshEnvTags *")]
        public RLMeshEnvTags* tags;

        [NativeTypeName("const RLMeshExtEnvServerOptions *")]
        public RLMeshExtEnvServerOptions* ext;

        [NativeTypeName("_Bool")]
        public byte close_env_on_shutdown;

        [NativeTypeName("uint8_t[7]")]
        public fixed byte _reserved[7];
    }

    internal unsafe partial struct RLMeshEnvAttributes
    {
        [NativeTypeName("size_t")]
        public UIntPtr struct_size;

        [NativeTypeName("const RLMeshSpace *")]
        public RLMeshSpace* observation_space;

        [NativeTypeName("const RLMeshSpace *")]
        public RLMeshSpace* action_space;

        [NativeTypeName("const char *")]
        public sbyte* render_mode;

        [NativeTypeName("const RLMeshValue *")]
        public RLMeshValue* metadata;

        [NativeTypeName("const char *")]
        public sbyte* id;
    }

    internal partial struct RLMeshEnvVtable
    {
        [NativeTypeName("size_t")]
        public UIntPtr struct_size;

        [NativeTypeName("RLMeshStatus (*)(void *, const int64_t *, const RLMeshValue *, RLMeshValue **, RLMeshValue **)")]
        public IntPtr reset;

        [NativeTypeName("RLMeshStatus (*)(void *, const RLMeshValue *, RLMeshValue **, double *, _Bool *, _Bool *, RLMeshValue **)")]
        public IntPtr step;

        [NativeTypeName("RLMeshStatus (*)(void *, const RLMeshValue *const *, size_t)")]
        public IntPtr plan;

        [NativeTypeName("RLMeshStatus (*)(void *, RLMeshValue **)")]
        public IntPtr render;

        [NativeTypeName("RLMeshStatus (*)(void *)")]
        public IntPtr close;

        [NativeTypeName("void (*)(void *)")]
        public IntPtr free_user_data;
    }

    internal partial struct RLMeshExtCancelToken
    {
    }

    [NativeTypeName("unsigned int")]
    internal enum RLMeshClockKind : uint
    {
        RLMESH_CLOCK_KIND_INVALID = 0,
        RLMESH_CLOCK_KIND_STEPPED = 1,
        RLMESH_CLOCK_KIND_WALL = 2,
    }

    [NativeTypeName("unsigned int")]
    internal enum RLMeshClockSpanKind : uint
    {
        RLMESH_CLOCK_SPAN_KIND_INVALID = 0,
        RLMESH_CLOCK_SPAN_KIND_NONE = 1,
        RLMESH_CLOCK_SPAN_KIND_TICKS = 2,
        RLMESH_CLOCK_SPAN_KIND_SECONDS = 3,
    }

    internal partial struct RLMeshClockSpan
    {
        public RLMeshClockSpanKind kind;

        [NativeTypeName("uint32_t")]
        public uint ticks;

        public double seconds;
    }

    internal unsafe partial struct RLMeshClock
    {
        [NativeTypeName("size_t")]
        public UIntPtr struct_size;

        public RLMeshClockSpan replan_every;

        public RLMeshClockSpan latency;

        public double tick_hz;

        public RLMeshClockKind kind;

        [NativeTypeName("_Bool")]
        public byte has_tick_hz;

        [NativeTypeName("uint8_t[3]")]
        public fixed byte _reserved[3];
    }

    internal partial struct RLMeshRunResult
    {
    }

    internal partial struct RLMeshRunHooks
    {
    }

    internal partial struct RLMeshRunContext
    {
    }

    [NativeTypeName("unsigned int")]
    internal enum RLMeshModelTargetKind : uint
    {
        RLMESH_MODEL_TARGET_KIND_INVALID = 0,
        RLMESH_MODEL_TARGET_KIND_MODEL = 1,
        RLMESH_MODEL_TARGET_KIND_RANDOM_SAMPLE = 3,
    }

    [NativeTypeName("unsigned int")]
    internal enum RLMeshEnvTargetKind : uint
    {
        RLMESH_ENV_TARGET_KIND_INVALID = 0,
        RLMESH_ENV_TARGET_KIND_ADDRESS = 1,
        RLMESH_ENV_TARGET_KIND_ENV_SERVER = 2,
        RLMESH_ENV_TARGET_KIND_ENV = 5,
        RLMESH_ENV_TARGET_KIND_VECTOR_ENV = 6,
        RLMESH_ENV_TARGET_KIND_ENV_FACTORY = 7,
    }

    internal unsafe partial struct RLMeshModelTarget
    {
        public RLMeshModelTargetKind kind;

        [NativeTypeName("const void *")]
        public void* handle;
    }

    internal unsafe partial struct RLMeshEnvTarget
    {
        public RLMeshEnvTargetKind kind;

        [NativeTypeName("const void *")]
        public void* handle;

        [NativeTypeName("const char *")]
        public sbyte* address;
    }

    internal unsafe partial struct RLMeshEpisodeResult
    {
        [NativeTypeName("size_t")]
        public UIntPtr struct_size;

        [NativeTypeName("int64_t")]
        public long index;

        [NativeTypeName("_Bool")]
        public byte has_seed;

        [NativeTypeName("int64_t")]
        public long seed;

        [NativeTypeName("int64_t")]
        public long steps;

        public double reward;

        [NativeTypeName("_Bool")]
        public byte terminated;

        [NativeTypeName("_Bool")]
        public byte truncated;

        [NativeTypeName("_Bool")]
        public byte has_success;

        [NativeTypeName("_Bool")]
        public byte success;

        public double duration_s;

        [NativeTypeName("_Bool")]
        public byte has_predict_ms;

        public double predict_ms;

        [NativeTypeName("_Bool")]
        public byte has_step_ms;

        public double step_ms;

        [NativeTypeName("_Bool")]
        public byte has_trial;

        [NativeTypeName("int64_t")]
        public long trial;

        [NativeTypeName("const char *")]
        public sbyte* end_reason;
    }

    internal unsafe partial struct RLMeshStepEvent
    {
        [NativeTypeName("size_t")]
        public UIntPtr struct_size;

        [NativeTypeName("int64_t")]
        public long episode;

        [NativeTypeName("_Bool")]
        public byte has_seed;

        [NativeTypeName("int64_t")]
        public long seed;

        [NativeTypeName("int64_t")]
        public long step;

        [NativeTypeName("const RLMeshValue *")]
        public RLMeshValue* observation;

        [NativeTypeName("const RLMeshValue *")]
        public RLMeshValue* action;

        public double reward;

        [NativeTypeName("_Bool")]
        public byte terminated;

        [NativeTypeName("_Bool")]
        public byte truncated;

        [NativeTypeName("const RLMeshValue *")]
        public RLMeshValue* info;

        public double predict_ms;

        public double step_ms;

        [NativeTypeName("const RLMeshRunContext *")]
        public RLMeshRunContext* context;

        [NativeTypeName("const RLMeshValue *")]
        public RLMeshValue* final_observation;
    }

    internal partial struct RLMeshFlow
    {
    }

    internal partial struct RLMeshRunHooksVtable
    {
        [NativeTypeName("size_t")]
        public UIntPtr struct_size;

        [NativeTypeName("RLMeshStatus (*)(void *, const RLMeshRunContext *, RLMeshFlow *)")]
        public IntPtr on_run_start;

        [NativeTypeName("RLMeshStatus (*)(void *, int64_t, const int64_t *, RLMeshFlow *)")]
        public IntPtr on_episode_start;

        [NativeTypeName("RLMeshStatus (*)(void *, const RLMeshStepEvent *, RLMeshFlow *)")]
        public IntPtr on_step;

        [NativeTypeName("RLMeshStatus (*)(void *, const RLMeshEpisodeResult *, RLMeshFlow *)")]
        public IntPtr on_episode_end;

        [NativeTypeName("RLMeshStatus (*)(void *, const RLMeshRunResult *)")]
        public IntPtr on_run_end;

        [NativeTypeName("void (*)(void *)")]
        public IntPtr free_user_data;
    }

    internal unsafe partial struct RLMeshRunOptions
    {
        [NativeTypeName("size_t")]
        public UIntPtr struct_size;

        [NativeTypeName("const int64_t *")]
        public long* seeds;

        [NativeTypeName("size_t")]
        public UIntPtr seeds_len;

        public RLMeshRunHooks* hooks;

        [NativeTypeName("const RLMeshExtCancelToken *")]
        public RLMeshExtCancelToken* cancel;

        [NativeTypeName("uint64_t")]
        public ulong episodes;

        [NativeTypeName("uint64_t")]
        public ulong max_episode_steps;

        public double max_episode_seconds;

        [NativeTypeName("uint64_t")]
        public ulong trial_index_base;

        [NativeTypeName("_Bool")]
        public byte has_episodes;

        [NativeTypeName("_Bool")]
        public byte has_max_episode_steps;

        [NativeTypeName("_Bool")]
        public byte has_max_episode_seconds;

        [NativeTypeName("_Bool")]
        public byte close_env;

        [NativeTypeName("_Bool")]
        public byte has_trust_entrypoints;

        [NativeTypeName("_Bool")]
        public byte trust_entrypoints;

        [NativeTypeName("_Bool")]
        public byte post_quantum_integrity;

        [NativeTypeName("uint8_t[1]")]
        public fixed byte _reserved[1];

        [NativeTypeName("const char *")]
        public sbyte* instruction;

        [NativeTypeName("const RLMeshClock *")]
        public RLMeshClock* clock;

        [NativeTypeName("const char *const *")]
        public sbyte** suites;

        [NativeTypeName("size_t")]
        public UIntPtr suites_len;
    }

    internal partial struct RLMeshBinding
    {
    }

    internal unsafe partial struct RLMeshBindOptions
    {
        [NativeTypeName("size_t")]
        public UIntPtr struct_size;

        [NativeTypeName("uint32_t")]
        public uint replan_every;

        [NativeTypeName("_Bool")]
        public byte has_replan_every;

        [NativeTypeName("_Bool")]
        public byte close_env;

        [NativeTypeName("_Bool")]
        public byte post_quantum_integrity;

        [NativeTypeName("uint8_t[1]")]
        public fixed byte _reserved[1];

        public RLMeshRunHooks* hooks;

        [NativeTypeName("const char *const *")]
        public sbyte** suites;

        [NativeTypeName("size_t")]
        public UIntPtr suites_len;
    }

    internal static unsafe partial class Native
    {
        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        [return: NativeTypeName("uint32_t")]
        public static extern uint rlmesh_abi_version();

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        [return: NativeTypeName("const char *")]
        public static extern sbyte* rlmesh_last_error_text();

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_last_error_status();

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshErrorClass rlmesh_last_error_class();

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        [return: NativeTypeName("const char *")]
        public static extern sbyte* rlmesh_last_error_code_str();

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_build_info(RLMeshBuildInfo* @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_set_warning_handler([NativeTypeName("RLMeshWarningHandlerFn")] IntPtr fn, void* user_data, [NativeTypeName("void (*)(void *)")] IntPtr free_user_data);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_tensor_new([NativeTypeName("const void *")] void* buffer, [NativeTypeName("size_t")] UIntPtr buffer_len, [NativeTypeName("const size_t *")] UIntPtr* shape, [NativeTypeName("size_t")] UIntPtr shape_len, RLMeshDType dtype, RLMeshTensor** @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern void rlmesh_tensor_free(RLMeshTensor* tensor);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshDType rlmesh_tensor_dtype([NativeTypeName("const RLMeshTensor *")] RLMeshTensor* tensor);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_tensor_shape([NativeTypeName("const RLMeshTensor *")] RLMeshTensor* tensor, [NativeTypeName("size_t *")] UIntPtr* @out, [NativeTypeName("size_t")] UIntPtr capacity, [NativeTypeName("size_t *")] UIntPtr* out_len);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_tensor_tobytes([NativeTypeName("const RLMeshTensor *")] RLMeshTensor* tensor, [NativeTypeName("struct RLMeshBytes *")] RLMeshBytes* @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshValueKind rlmesh_value_kind([NativeTypeName("const RLMeshValue *")] RLMeshValue* value);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshValue* rlmesh_value_clone([NativeTypeName("const RLMeshValue *")] RLMeshValue* value);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        [return: NativeTypeName("_Bool")]
        public static extern byte rlmesh_value_equals([NativeTypeName("const RLMeshValue *")] RLMeshValue* a, [NativeTypeName("const RLMeshValue *")] RLMeshValue* b);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern void rlmesh_value_free(RLMeshValue* value);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_value_none(RLMeshValue** @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_value_bool([NativeTypeName("_Bool")] byte v, RLMeshValue** @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_value_int([NativeTypeName("int64_t")] long v, RLMeshValue** @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_value_float(double v, RLMeshValue** @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_value_text(RLMeshStr v, RLMeshValue** @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_value_bytes([NativeTypeName("const uint8_t *")] byte* data, [NativeTypeName("size_t")] UIntPtr len, RLMeshValue** @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_value_tensor([NativeTypeName("const RLMeshTensor *")] RLMeshTensor* tensor, RLMeshValue** @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_value_list([NativeTypeName("RLMeshValue *const *")] RLMeshValue** items, [NativeTypeName("size_t")] UIntPtr n, RLMeshValue** @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_value_tuple([NativeTypeName("RLMeshValue *const *")] RLMeshValue** items, [NativeTypeName("size_t")] UIntPtr n, RLMeshValue** @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_value_dict([NativeTypeName("const RLMeshStr *")] RLMeshStr* keys, [NativeTypeName("RLMeshValue *const *")] RLMeshValue** values, [NativeTypeName("size_t")] UIntPtr n, RLMeshValue** @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_value_as_bool([NativeTypeName("const RLMeshValue *")] RLMeshValue* value, [NativeTypeName("_Bool *")] bool* @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_value_as_int([NativeTypeName("const RLMeshValue *")] RLMeshValue* value, [NativeTypeName("int64_t *")] long* @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_value_as_float([NativeTypeName("const RLMeshValue *")] RLMeshValue* value, double* @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_value_as_text([NativeTypeName("const RLMeshValue *")] RLMeshValue* value, RLMeshStr* @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_value_as_bytes([NativeTypeName("const RLMeshValue *")] RLMeshValue* value, [NativeTypeName("const uint8_t **")] byte** out_data, [NativeTypeName("size_t *")] UIntPtr* out_len);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_value_as_tensor([NativeTypeName("const RLMeshValue *")] RLMeshValue* value, RLMeshTensor** @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_value_len([NativeTypeName("const RLMeshValue *")] RLMeshValue* value, [NativeTypeName("size_t *")] UIntPtr* @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_value_get([NativeTypeName("const RLMeshValue *")] RLMeshValue* value, [NativeTypeName("size_t")] UIntPtr i, [NativeTypeName("const RLMeshValue **")] RLMeshValue** @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_value_dict_key_at([NativeTypeName("const RLMeshValue *")] RLMeshValue* value, [NativeTypeName("size_t")] UIntPtr i, RLMeshStr* @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_value_dict_value_at([NativeTypeName("const RLMeshValue *")] RLMeshValue* value, [NativeTypeName("size_t")] UIntPtr i, [NativeTypeName("const RLMeshValue **")] RLMeshValue** @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern void rlmesh_bytes_free(RLMeshBytes bytes);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern void rlmesh_space_free(RLMeshSpace* space);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        [return: NativeTypeName("const RLMeshSpaceSpec *")]
        public static extern RLMeshSpaceSpec* rlmesh_space_spec([NativeTypeName("const RLMeshSpace *")] RLMeshSpace* space);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_space_seed([NativeTypeName("const RLMeshSpace *")] RLMeshSpace* space, [NativeTypeName("const uint64_t *")] ulong* seed, [NativeTypeName("uint64_t *")] ulong* out_seed);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_space_sample([NativeTypeName("const RLMeshSpace *")] RLMeshSpace* space, RLMeshValue** @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        [return: NativeTypeName("_Bool")]
        public static extern byte rlmesh_space_contains([NativeTypeName("const RLMeshSpace *")] RLMeshSpace* space, [NativeTypeName("const RLMeshValue *")] RLMeshValue* value);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_space_repr([NativeTypeName("const RLMeshSpace *")] RLMeshSpace* space, RLMeshBytes* @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_box_new(RLMeshBound low, RLMeshBound high, [NativeTypeName("const int64_t *")] long* shape, [NativeTypeName("size_t")] UIntPtr shape_len, [NativeTypeName("const RLMeshBoxOptions *")] RLMeshBoxOptions* options, [NativeTypeName("RLMeshBox **")] RLMeshSpace** @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_discrete_new([NativeTypeName("int64_t")] long n, [NativeTypeName("const RLMeshDiscreteOptions *")] RLMeshDiscreteOptions* options, [NativeTypeName("RLMeshDiscrete **")] RLMeshSpace** @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_dict_new([NativeTypeName("const RLMeshStr *")] RLMeshStr* spaces_keys, [NativeTypeName("const RLMeshSpaceSpec *const *")] RLMeshSpaceSpec** spaces, [NativeTypeName("size_t")] UIntPtr spaces_len, [NativeTypeName("RLMeshDict **")] RLMeshSpace** @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_multi_binary_new([NativeTypeName("const int64_t *")] long* shape, [NativeTypeName("size_t")] UIntPtr shape_len, RLMeshSpace** @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_multi_discrete_new([NativeTypeName("const int64_t *")] long* nvec, [NativeTypeName("size_t")] UIntPtr nvec_len, RLMeshDType dtype, RLMeshSpace** @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_text_new([NativeTypeName("int64_t")] long max_length, [NativeTypeName("int64_t")] long min_length, [NativeTypeName("const char *")] sbyte* charset, RLMeshSpace** @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_tuple_new([NativeTypeName("const RLMeshSpaceSpec *const *")] RLMeshSpaceSpec** spaces, [NativeTypeName("size_t")] UIntPtr spaces_len, RLMeshSpace** @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern void rlmesh_env_tags_free(RLMeshEnvTags* value);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_env_tags_new([NativeTypeName("const RLMeshEnvTagsDesc *")] RLMeshEnvTagsDesc* desc, RLMeshEnvTags** @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_adapters_tag(RLMeshEnv* env, [NativeTypeName("const RLMeshEnvTags *")] RLMeshEnvTags* tags, [NativeTypeName("const RLMeshTagOptions *")] RLMeshTagOptions* options);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_env_new([NativeTypeName("const RLMeshEnvVtable *")] RLMeshEnvVtable* env_vtable, void* user_data, [NativeTypeName("const RLMeshEnvAttributes *")] RLMeshEnvAttributes* env_attributes, RLMeshEnv** @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern void rlmesh_env_free(RLMeshEnv* env);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_env_server_new([NativeTypeName("RLMeshEnv *const *")] RLMeshEnv** envs, [NativeTypeName("size_t")] UIntPtr envs_len, [NativeTypeName("const RLMeshEnvServerOptions *")] RLMeshEnvServerOptions* options, RLMeshEnvServer** @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_env_server_address([NativeTypeName("const RLMeshEnvServer *")] RLMeshEnvServer* env_server, RLMeshBytes* @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_env_server_start(RLMeshEnvServer* env_server);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_env_server_wait(RLMeshEnvServer* env_server, [NativeTypeName("const double *")] double* timeout, [NativeTypeName("_Bool *")] bool* out_stopped);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_env_server_shutdown(RLMeshEnvServer* env_server);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_env_server_repr([NativeTypeName("const RLMeshEnvServer *")] RLMeshEnvServer* env_server, RLMeshBytes* @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern void rlmesh_env_server_free(RLMeshEnvServer* env_server);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshEnvTarget rlmesh_address_target([NativeTypeName("const char *")] sbyte* value);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshEnvTarget rlmesh_env_target([NativeTypeName("const RLMeshEnv *")] RLMeshEnv* env);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern void rlmesh_run_result_free(RLMeshRunResult* run_result);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_run_hooks_new([NativeTypeName("const RLMeshRunHooksVtable *")] RLMeshRunHooksVtable* run_hooks_vtable, void* user_data, RLMeshRunHooks** @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern void rlmesh_run_hooks_free(RLMeshRunHooks* run_hooks);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_run(RLMeshModelTarget model, RLMeshEnvTarget env, [NativeTypeName("const RLMeshRunOptions *")] RLMeshRunOptions* options, RLMeshRunResult** @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_bind(RLMeshModelTarget model, RLMeshEnvTarget target, [NativeTypeName("const RLMeshBindOptions *")] RLMeshBindOptions* options, RLMeshBinding** @out);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_binding_reset(RLMeshBinding* binding, [NativeTypeName("const int64_t *")] long* seed, [NativeTypeName("const RLMeshValue *")] RLMeshValue* options, RLMeshValue** out_observation, RLMeshValue** out_info);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern RLMeshStatus rlmesh_binding_step(RLMeshBinding* binding, [NativeTypeName("const RLMeshValue *")] RLMeshValue* action, RLMeshValue** out_observation, double* out_reward, [NativeTypeName("_Bool *")] bool* out_terminated, [NativeTypeName("_Bool *")] bool* out_truncated, RLMeshValue** out_info);

        [DllImport("rlmesh_capi", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        public static extern void rlmesh_callback_set_error_class(RLMeshErrorClass error_class, [NativeTypeName("const char *")] sbyte* message);
    }

    /// <summary>Defines the type of a member as it was used in the native signature.</summary>
    [AttributeUsage(AttributeTargets.Struct | AttributeTargets.Enum | AttributeTargets.Property | AttributeTargets.Field | AttributeTargets.Parameter | AttributeTargets.ReturnValue, AllowMultiple = false, Inherited = true)]
    [Conditional("DEBUG")]
    internal sealed partial class NativeTypeNameAttribute : Attribute
    {
        private readonly string _name;

        /// <summary>Initializes a new instance of the <see cref="NativeTypeNameAttribute" /> class.</summary>
        /// <param name="name">The name of the type that was used in the native signature.</param>
        public NativeTypeNameAttribute(string name)
        {
            _name = name;
        }

        /// <summary>Gets the name of the type that was used in the native signature.</summary>
        public string Name => _name;
    }

    /// <summary>Defines the annotation found in a native declaration.</summary>
    [AttributeUsage(AttributeTargets.Struct | AttributeTargets.Enum | AttributeTargets.Property | AttributeTargets.Field | AttributeTargets.Parameter | AttributeTargets.ReturnValue, AllowMultiple = true, Inherited = false)]
    [Conditional("DEBUG")]
    internal sealed partial class NativeAnnotationAttribute : Attribute
    {
        private readonly string _annotation;

        /// <summary>Initializes a new instance of the <see cref="NativeAnnotationAttribute" /> class.</summary>
        /// <param name="annotation">The annotation that was used in the native declaration.</param>
        public NativeAnnotationAttribute(string annotation)
        {
            _annotation = annotation;
        }

        /// <summary>Gets the annotation that was used in the native declaration.</summary>
        public string Annotation => _annotation;
    }
}
