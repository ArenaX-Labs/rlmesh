/* RLMesh C ABI — experimental. Supports a C/C++ model driving a remote environment and a
 * C/C++ environment served to remote models. RLMesh uses the same nouns and constructs
 * in every language, following each language's conventions. */
#ifndef RLMESH_H
#define RLMESH_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Vendored verbatim from dmlc/dlpack v1.0, include/dlpack/dlpack.h.
 * Copyright (c) 2017 by Contributors. Licensed under Apache-2.0;
 * see dlpack.LICENSE for the complete license and disclaimer.
 * https://github.com/dmlc/dlpack/tree/v1.0
 * Keep this upstream block unchanged, including its own include guard. */
/* clang-format off */
#if defined(__cplusplus) && __cplusplus < 201103L && defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
#pragma GCC diagnostic ignored "-Wc++11-extensions"
#if !defined(__clang__)
/* GCC diagnoses upstream's trailing enum commas as pedantic in C++98. */
#pragma GCC diagnostic ignored "-Wpedantic"
#endif
#endif
/*!
 *  Copyright (c) 2017 by Contributors
 * \file dlpack.h
 * \brief The common header of DLPack.
 */
#ifndef DLPACK_DLPACK_H_
#define DLPACK_DLPACK_H_

/**
 * \brief Compatibility with C++
 */
#ifdef __cplusplus
#define DLPACK_EXTERN_C extern "C"
#else
#define DLPACK_EXTERN_C
#endif

/*! \brief The current major version of dlpack */
#define DLPACK_MAJOR_VERSION 1

/*! \brief The current minor version of dlpack */
#define DLPACK_MINOR_VERSION 0

/*! \brief DLPACK_DLL prefix for windows */
#ifdef _WIN32
#ifdef DLPACK_EXPORTS
#define DLPACK_DLL __declspec(dllexport)
#else
#define DLPACK_DLL __declspec(dllimport)
#endif
#else
#define DLPACK_DLL
#endif

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/*!
 * \brief The DLPack version.
 *
 * A change in major version indicates that we have changed the
 * data layout of the ABI - DLManagedTensorVersioned.
 *
 * A change in minor version indicates that we have added new
 * code, such as a new device type, but the ABI is kept the same.
 *
 * If an obtained DLPack tensor has a major version that disagrees
 * with the version number specified in this header file
 * (i.e. major != DLPACK_MAJOR_VERSION), the consumer must call the deleter
 * (and it is safe to do so). It is not safe to access any other fields
 * as the memory layout will have changed.
 *
 * In the case of a minor version mismatch, the tensor can be safely used as
 * long as the consumer knows how to interpret all fields. Minor version
 * updates indicate the addition of enumeration values.
 */
typedef struct {
  /*! \brief DLPack major version. */
  uint32_t major;
  /*! \brief DLPack minor version. */
  uint32_t minor;
} DLPackVersion;

/*!
 * \brief The device type in DLDevice.
 */
#ifdef __cplusplus
typedef enum : int32_t {
#else
typedef enum {
#endif
  /*! \brief CPU device */
  kDLCPU = 1,
  /*! \brief CUDA GPU device */
  kDLCUDA = 2,
  /*!
   * \brief Pinned CUDA CPU memory by cudaMallocHost
   */
  kDLCUDAHost = 3,
  /*! \brief OpenCL devices. */
  kDLOpenCL = 4,
  /*! \brief Vulkan buffer for next generation graphics. */
  kDLVulkan = 7,
  /*! \brief Metal for Apple GPU. */
  kDLMetal = 8,
  /*! \brief Verilog simulator buffer */
  kDLVPI = 9,
  /*! \brief ROCm GPUs for AMD GPUs */
  kDLROCM = 10,
  /*!
   * \brief Pinned ROCm CPU memory allocated by hipMallocHost
   */
  kDLROCMHost = 11,
  /*!
   * \brief Reserved extension device type,
   * used for quickly test extension device
   * The semantics can differ depending on the implementation.
   */
  kDLExtDev = 12,
  /*!
   * \brief CUDA managed/unified memory allocated by cudaMallocManaged
   */
  kDLCUDAManaged = 13,
  /*!
   * \brief Unified shared memory allocated on a oneAPI non-partititioned
   * device. Call to oneAPI runtime is required to determine the device
   * type, the USM allocation type and the sycl context it is bound to.
   *
   */
  kDLOneAPI = 14,
  /*! \brief GPU support for next generation WebGPU standard. */
  kDLWebGPU = 15,
  /*! \brief Qualcomm Hexagon DSP */
  kDLHexagon = 16,
  /*! \brief Microsoft MAIA devices */
  kDLMAIA = 17,
} DLDeviceType;

/*!
 * \brief A Device for Tensor and operator.
 */
typedef struct {
  /*! \brief The device type used in the device. */
  DLDeviceType device_type;
  /*!
   * \brief The device index.
   * For vanilla CPU memory, pinned memory, or managed memory, this is set to 0.
   */
  int32_t device_id;
} DLDevice;

/*!
 * \brief The type code options DLDataType.
 */
typedef enum {
  /*! \brief signed integer */
  kDLInt = 0U,
  /*! \brief unsigned integer */
  kDLUInt = 1U,
  /*! \brief IEEE floating point */
  kDLFloat = 2U,
  /*!
   * \brief Opaque handle type, reserved for testing purposes.
   * Frameworks need to agree on the handle data type for the exchange to be well-defined.
   */
  kDLOpaqueHandle = 3U,
  /*! \brief bfloat16 */
  kDLBfloat = 4U,
  /*!
   * \brief complex number
   * (C/C++/Python layout: compact struct per complex number)
   */
  kDLComplex = 5U,
  /*! \brief boolean */
  kDLBool = 6U,
} DLDataTypeCode;

/*!
 * \brief The data type the tensor can hold. The data type is assumed to follow the
 * native endian-ness. An explicit error message should be raised when attempting to
 * export an array with non-native endianness
 *
 *  Examples
 *   - float: type_code = 2, bits = 32, lanes = 1
 *   - float4(vectorized 4 float): type_code = 2, bits = 32, lanes = 4
 *   - int8: type_code = 0, bits = 8, lanes = 1
 *   - std::complex<float>: type_code = 5, bits = 64, lanes = 1
 *   - bool: type_code = 6, bits = 8, lanes = 1 (as per common array library convention, the underlying storage size of bool is 8 bits)
 */
typedef struct {
  /*!
   * \brief Type code of base types.
   * We keep it uint8_t instead of DLDataTypeCode for minimal memory
   * footprint, but the value should be one of DLDataTypeCode enum values.
   * */
  uint8_t code;
  /*!
   * \brief Number of bits, common choices are 8, 16, 32.
   */
  uint8_t bits;
  /*! \brief Number of lanes in the type, used for vector types. */
  uint16_t lanes;
} DLDataType;

/*!
 * \brief Plain C Tensor object, does not manage memory.
 */
typedef struct {
  /*!
   * \brief The data pointer points to the allocated data. This will be CUDA
   * device pointer or cl_mem handle in OpenCL. It may be opaque on some device
   * types. This pointer is always aligned to 256 bytes as in CUDA. The
   * `byte_offset` field should be used to point to the beginning of the data.
   *
   * Note that as of Nov 2021, multiply libraries (CuPy, PyTorch, TensorFlow,
   * TVM, perhaps others) do not adhere to this 256 byte aligment requirement
   * on CPU/CUDA/ROCm, and always use `byte_offset=0`.  This must be fixed
   * (after which this note will be updated); at the moment it is recommended
   * to not rely on the data pointer being correctly aligned.
   *
   * For given DLTensor, the size of memory required to store the contents of
   * data is calculated as follows:
   *
   * \code{.c}
   * static inline size_t GetDataSize(const DLTensor* t) {
   *   size_t size = 1;
   *   for (tvm_index_t i = 0; i < t->ndim; ++i) {
   *     size *= t->shape[i];
   *   }
   *   size *= (t->dtype.bits * t->dtype.lanes + 7) / 8;
   *   return size;
   * }
   * \endcode
   *
   * Note that if the tensor is of size zero, then the data pointer should be
   * set to `NULL`.
   */
  void* data;
  /*! \brief The device of the tensor */
  DLDevice device;
  /*! \brief Number of dimensions */
  int32_t ndim;
  /*! \brief The data type of the pointer*/
  DLDataType dtype;
  /*! \brief The shape of the tensor */
  int64_t* shape;
  /*!
   * \brief strides of the tensor (in number of elements, not bytes)
   *  can be NULL, indicating tensor is compact and row-majored.
   */
  int64_t* strides;
  /*! \brief The offset in bytes to the beginning pointer to data */
  uint64_t byte_offset;
} DLTensor;

/*!
 * \brief C Tensor object, manage memory of DLTensor. This data structure is
 *  intended to facilitate the borrowing of DLTensor by another framework. It is
 *  not meant to transfer the tensor. When the borrowing framework doesn't need
 *  the tensor, it should call the deleter to notify the host that the resource
 *  is no longer needed.
 *
 * \note This data structure is used as Legacy DLManagedTensor
 *       in DLPack exchange and is deprecated after DLPack v0.8
 *       Use DLManagedTensorVersioned instead.
 *       This data structure may get renamed or deleted in future versions.
 *
 * \sa DLManagedTensorVersioned
 */
typedef struct DLManagedTensor {
  /*! \brief DLTensor which is being memory managed */
  DLTensor dl_tensor;
  /*! \brief the context of the original host framework of DLManagedTensor in
   *   which DLManagedTensor is used in the framework. It can also be NULL.
   */
  void * manager_ctx;
  /*!
   * \brief Destructor - this should be called
   * to destruct the manager_ctx  which backs the DLManagedTensor. It can be
   * NULL if there is no way for the caller to provide a reasonable destructor.
   * The destructor deletes the argument self as well.
   */
  void (*deleter)(struct DLManagedTensor * self);
} DLManagedTensor;

// bit masks used in in the DLManagedTensorVersioned

/*! \brief bit mask to indicate that the tensor is read only. */
#define DLPACK_FLAG_BITMASK_READ_ONLY (1UL << 0UL)

/*!
 * \brief bit mask to indicate that the tensor is a copy made by the producer.
 *
 * If set, the tensor is considered solely owned throughout its lifetime by the
 * consumer, until the producer-provided deleter is invoked.
 */
#define DLPACK_FLAG_BITMASK_IS_COPIED (1UL << 1UL)

/*!
 * \brief A versioned and managed C Tensor object, manage memory of DLTensor.
 *
 * This data structure is intended to facilitate the borrowing of DLTensor by
 * another framework. It is not meant to transfer the tensor. When the borrowing
 * framework doesn't need the tensor, it should call the deleter to notify the
 * host that the resource is no longer needed.
 *
 * \note This is the current standard DLPack exchange data structure.
 */
struct DLManagedTensorVersioned {
  /*!
   * \brief The API and ABI version of the current managed Tensor
   */
  DLPackVersion version;
  /*!
   * \brief the context of the original host framework.
   *
   * Stores DLManagedTensorVersioned is used in the
   * framework. It can also be NULL.
   */
  void *manager_ctx;
  /*!
   * \brief Destructor.
   *
   * This should be called to destruct manager_ctx which holds the DLManagedTensorVersioned.
   * It can be NULL if there is no way for the caller to provide a reasonable
   * destructor. The destructor deletes the argument self as well.
   */
  void (*deleter)(struct DLManagedTensorVersioned *self);
  /*!
   * \brief Additional bitmask flags information about the tensor.
   *
   * By default the flags should be set to 0.
   *
   * \note Future ABI changes should keep everything until this field
   *       stable, to ensure that deleter can be correctly called.
   *
   * \sa DLPACK_FLAG_BITMASK_READ_ONLY
   * \sa DLPACK_FLAG_BITMASK_IS_COPIED
   */
  uint64_t flags;
  /*! \brief DLTensor which is being memory managed */
  DLTensor dl_tensor;
};

#ifdef __cplusplus
}  // DLPACK_EXTERN_C
#endif
#endif  // DLPACK_DLPACK_H_
#if defined(__cplusplus) && __cplusplus < 201103L && defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
/* clang-format on */
#if !defined(DLPACK_MAJOR_VERSION) || DLPACK_MAJOR_VERSION < 1
#error "RLMesh requires DLPack 1.0 or newer; include rlmesh.h before a pre-1.0 dlpack.h"
#endif

/* Symbol visibility. A consumer needs nothing on ELF/Mach-O; on Windows it gets
 * __declspec(dllimport) unless it defines RLMESH_STATIC (static link). The
 * library's own build defines RLMESH_BUILD_DLL. */
#if defined(_WIN32) && !defined(RLMESH_STATIC)
#ifdef RLMESH_BUILD_DLL
#define RLMESH_API __declspec(dllexport)
#else
#define RLMESH_API __declspec(dllimport)
#endif
#elif defined(__GNUC__)
#define RLMESH_API __attribute__((visibility("default")))
#else
#define RLMESH_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Binary ABI generation — bumped ONLY on a binary-incompatible change (a
 * repr(C) layout/enum-discriminant change, an extern "C" signature retype, or a
 * symbol removal). Decoupled from the package semver below, which can't express
 * an ABI break. Appending a struct_size-guarded vtable/config field is NOT a
 * break. */
#define RLMESH_ABI_VERSION 7

RLMESH_API uint32_t rlmesh_abi_version(void);

/* Nonzero when the linked library's ABI generation matches the one this header
 * was compiled against. SONAME-linked consumers are already gated by the loader
 * (librlmesh_capi.so.N); this is for dlopen / raw-path consumers that bypass it. */
static inline int rlmesh_abi_check(void) { return RLMESH_ABI_VERSION == rlmesh_abi_version(); }

/* This header's package version, in SemVer. rlmesh_build_info() reports the linked
 * library's. */
#define RLMESH_VERSION "0.2.0-alpha.8"

/* Signals: creating a model, env or remote env handle sets SIGPIPE to ignored (POSIX), unless
 * the host already installed a handler for it. The transport's socket writes
 * cannot opt out of SIGPIPE, and its default action would kill the host when a
 * peer disconnects mid-write; with it ignored, that write fails with EPIPE.
 *
 * Ctrl-C (POSIX) cancels a run, unless your program has a SIGINT handler: then that gets it. */

/* ---- status + errors ---------------------------------------------------- */

/* Each nonzero status identifies an error class; a class without a status of its own
 * (RECOVERABLE_ENVIRONMENT_EXCEPTION, ADAPTER_RESOLUTION_ERROR) returns its parent's,
 * and rlmesh_last_error_class() reports the exact class. */
typedef enum RLMeshStatus {
  RLMESH_OK = 0,
  RLMESH_ERR_INVALID_ARGUMENT = 1, /* ValueError, AdapterResolutionError */
  RLMESH_ERR_ENVIRONMENT = 3,      /* (Recoverable)EnvironmentException */
  RLMESH_ERR_MODEL = 4,            /* ModelException */
  RLMESH_ERR_CONNECTION = 5,       /* ConnectionError */
  RLMESH_ERR_TIMEOUT = 6,          /* TimeoutError */
  RLMESH_ERR_PANIC = 7,            /* a Rust panic; class RLMeshException */
  RLMESH_ERR_CANCELLED = 8,        /* KeyboardInterrupt */
  RLMESH_ERR_PROTOCOL = 9,         /* ProtocolException */
  RLMESH_ERR_TYPE = 10,            /* TypeError */
  RLMESH_ERR_RUNTIME = 11,         /* RuntimeError: misuse, local refusals */
  RLMESH_ERR_OS = 12,              /* OSError */
  RLMESH_ERR_INTERNAL = 99         /* RLMeshException */
} RLMeshStatus;

/* The exact class of an error. */
typedef enum RLMeshErrorClass {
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
  RLMESH_ERROR_CLASS_KEYBOARD_INTERRUPT = 13
} RLMeshErrorClass;

/* An environment error's code (the wire numbers). */
typedef enum RLMeshErrorCode {
  RLMESH_ERROR_CODE_UNSPECIFIED = 0,
  RLMESH_ERROR_CODE_TIMEOUT = 1,
  RLMESH_ERROR_CODE_INVALID_ACTION = 2,
  RLMESH_ERROR_CODE_NOT_READY = 3,
  RLMESH_ERROR_CODE_BUSY = 4,
  RLMESH_ERROR_CODE_UNSUPPORTED = 5,
  RLMESH_ERROR_CODE_INTERNAL = 10,
  RLMESH_ERROR_CODE_CRASHED = 11,
  RLMESH_ERROR_CODE_CANCELLED = 12,
  RLMESH_ERROR_CODE_CLOSED = 13
} RLMeshErrorCode;

/* A model error's code (the wire numbers). */
typedef enum RLMeshModelErrorCode {
  RLMESH_MODEL_ERROR_CODE_UNSPECIFIED = 0,
  RLMESH_MODEL_ERROR_CODE_INVALID_REQUEST = 2,
  RLMESH_MODEL_ERROR_CODE_NOT_CONFIGURED = 3,
  RLMESH_MODEL_ERROR_CODE_BUSY = 4,
  RLMESH_MODEL_ERROR_CODE_UNSUPPORTED = 5,
  RLMESH_MODEL_ERROR_CODE_INTERNAL = 10,
  RLMESH_MODEL_ERROR_CODE_CANCELLED = 12,
  RLMESH_MODEL_ERROR_CODE_CLOSED = 13
} RLMeshModelErrorCode;

/* The message of the last call that failed on THIS thread, valid until the next one that does;
 * NULL if none. A call that succeeds keeps it. The message is "[CODE]
 * message" for an environment or model error, "operation timed out after 5s" for a
 * timeout, with what it waited for when that is known. The recoverable flag is nonzero only for a
 * recoverable environment or model error. */
RLMESH_API const char* rlmesh_last_error_message(void);
RLMESH_API int rlmesh_last_error_is_recoverable(void);
/* The same message without the "[CODE] " of an environment or model error, with the same
 * lifetime. rlmesh_last_error_code_str has the code. */
RLMESH_API const char* rlmesh_last_error_text(void);

/* The status that same call recorded — RLMESH_OK when none is. Redundant after
 * a status-returning call (it returned the same code); it is the only status
 * channel the pointer-returning calls have, since they report failure by
 * returning NULL. */
RLMESH_API RLMeshStatus rlmesh_last_error_status(void);

/* The exact class that same call recorded; RLMESH_ERROR_CLASS_INVALID when
 * none is. */
RLMESH_API RLMeshErrorClass rlmesh_last_error_class(void);

/* The last error's code: writes the wire number of an RLMeshErrorCode (an
 * environment class) or an RLMeshModelErrorCode (the model class) to `*out`
 * and returns true; returns false with `*out` untouched for any other class.
 * rlmesh_last_error_code_str() is the code's text ("BUSY"), or NULL with no
 * code; it has the same lifetime. */
RLMESH_API bool rlmesh_last_error_code(int32_t* out);
RLMESH_API const char* rlmesh_last_error_code_str(void);

/* Static text of a code ("INVALID_ACTION"), or NULL for an unknown value. */
RLMESH_API const char* rlmesh_error_code_str(RLMeshErrorCode code);
RLMESH_API const char* rlmesh_model_error_code_str(RLMeshModelErrorCode code);

/* Errors in a callback. A call that failed has recorded its message, so a callback that returns
 * its status passes the message on, whatever cleanup came between. Set your own with
 * rlmesh_callback_set_error or rlmesh_callback_set_error_class.
 *
 * Freeing in a callback. A call, a run, a binding and a server hold what they use, so a callback
 * may free any object your program made, its own included: the free returns at once, and the object
 * is released when the last of them is done with it. No other thread may be using it. */

/* ---- build info, editions, warnings -------------------------------------- */

/* How a build was made. */
typedef enum RLMeshBuildSource {
  RLMESH_BUILD_SOURCE_INVALID = 0,
  RLMESH_BUILD_SOURCE_RELEASE = 1, /* "release" */
  RLMESH_BUILD_SOURCE_PACKAGE = 2, /* "package" */
  RLMESH_BUILD_SOURCE_GIT = 3      /* "git" */
} RLMeshBuildSource;

/* The canonical spelling ("release"), static; NULL for INVALID or an unknown value. */
RLMESH_API const char* rlmesh_build_source_str(RLMeshBuildSource source);

/* The linked library's identity. Every string is static, NUL-terminated UTF-8 with
 * process lifetime; nothing is freed. git is the short commit a source build was
 * stamped from, NULL otherwise. session_wire_revision is the session wire revision the library
 * speaks (two builds on different revisions cannot talk), 0 from a library built
 * before the field. */
typedef struct RLMeshBuildInfo {
  size_t struct_size;
  const char* version;
  const char* protocol_generation;
  const char* workflow_edition; /* the newest bare YYYY.MM edition this build knows */
  RLMeshBuildSource build_source;
  uint32_t session_wire_revision;
  const char* git;
} RLMeshBuildInfo;
#define RLMESH_BUILD_INFO_INIT \
  {sizeof(RLMeshBuildInfo), NULL, NULL, NULL, RLMESH_BUILD_SOURCE_INVALID, 0, NULL}
#define RLMESH_BUILD_INFO_MIN_SIZE (offsetof(RLMeshBuildInfo, git) + sizeof(const char*))

/* Fill `*out` (initialized with RLMESH_BUILD_INFO_INIT). */
RLMESH_API RLMeshStatus rlmesh_build_info(RLMeshBuildInfo* out);
struct RLMeshBytes; /* defined below */

/* The newest bare YYYY.MM workflow edition this build knows (static): the value to
 * declare. A served model or factory env runs at its declaration (the vtable's or
 * factory attributes' workflow_edition), else at the oldest edition this build
 * knows; a plain env declares nothing. An edition this build does not know is
 * RLMESH_ERR_INVALID_ARGUMENT. */
RLMESH_API const char* rlmesh_current_workflow_edition(void);

/* The describe envelope's metadata key and schema version, and the reset
 * option key an env declares its reset options under. */
#define RLMESH_DESCRIBE_METADATA_KEY "rlmesh.describe.v1"
#define RLMESH_DESCRIBE_SCHEMA_VERSION 1
#define RLMESH_ENV_RESET_OPTIONS_KEY "rlmesh.env.v1.reset_options"
/* Env metadata keys for a run's clock. TICK_HZ holds the env's step rate, a positive number
 * of steps per second: a run turns a clock's seconds into ticks at it. CHUNK holds how many
 * upcoming actions the env takes at once, a whole number from 1 to 1024 (absent: 1): a run
 * then hands each chunk to the env's `plan` before it steps the first action. An env from a
 * factory declares both in its own metadata. */
#define RLMESH_ENV_TICK_HZ_KEY "rlmesh.env.v1.tick_hz"
#define RLMESH_ENV_CHUNK_KEY "rlmesh.env.v1.chunk"

/* A warning's category. */
typedef enum RLMeshWarningCategory {
  RLMESH_WARNING_CATEGORY_INVALID = 0,
  RLMESH_WARNING_CATEGORY_USER_WARNING = 1,
  RLMESH_WARNING_CATEGORY_RUNTIME_WARNING = 2,
  RLMESH_WARNING_CATEGORY_WORKFLOW_EDITION_WARNING = 3 /* a USER_WARNING */
} RLMeshWarningCategory;

/* The class name ("UserWarning"), static; NULL for INVALID or an unknown value.
 * rlmesh_warning_category_is_subclass tests class inheritance, including identity. */
RLMESH_API const char* rlmesh_warning_category_name(RLMeshWarningCategory category);
RLMESH_API bool rlmesh_warning_category_is_subclass(RLMeshWarningCategory cls,
                                                    RLMeshWarningCategory base);

/* A warning handler: `message` is NUL-terminated UTF-8, borrowed for the call.
 * Return RLMESH_OK, or nonzero (after rlmesh_callback_set_error for the text)
 * to fail the call that warned with that error. Called on the thread that
 * warned; it must be thread-safe. */
typedef RLMeshStatus (*RLMeshWarningHandlerFn)(void* user_data, RLMeshWarningCategory category,
                                               const char* message);

/* Install the process-wide warning handler; a NULL `fn` restores the default,
 * one line to stderr ("rlmesh: <Category>: <message>") per distinct warning.
 * A NULL `fn` with a non-NULL `user_data` or `free_user_data` is
 * RLMESH_ERR_INVALID_ARGUMENT and keeps the installed handler. On RLMESH_OK the
 * library owns `user_data` and calls `free_user_data` (NULL = none) once,
 * after the handler is replaced and every call of it has returned. */
RLMESH_API RLMeshStatus rlmesh_set_warning_handler(RLMeshWarningHandlerFn fn, void* user_data,
                                                   void (*free_user_data)(void* user_data));

/* ---- dtype + tensor ----------------------------------------------------- */

/* An element dtype with its canonical string spelling. The numbers are the wire's.
 * RLMESH_DTYPE_OTHER exists only for Adapters' tolerant dtype fields; every spaces input
 * refuses it, as it refuses INVALID and unknown values, and no spaces output returns it. */
typedef enum RLMeshDType {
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
  RLMESH_DTYPE_OTHER = 1000
} RLMeshDType;

/* The canonical spelling ("float32"), static storage; NULL for INVALID, OTHER or an
 * unknown value. */
RLMESH_API const char* rlmesh_dtype_str(RLMeshDType dtype);

/* A space's kind; output only. UNKNOWN is a spec with no payload and what a NULL handle
 * reads. */
typedef enum RLMeshSpaceKind {
  RLMESH_SPACE_KIND_UNKNOWN = 0,
  RLMESH_SPACE_KIND_BOX = 1,
  RLMESH_SPACE_KIND_DISCRETE = 2,
  RLMESH_SPACE_KIND_MULTI_BINARY = 3,
  RLMESH_SPACE_KIND_MULTI_DISCRETE = 4,
  RLMESH_SPACE_KIND_TEXT = 5,
  RLMESH_SPACE_KIND_DICT = 10,
  RLMESH_SPACE_KIND_TUPLE = 11
} RLMeshSpaceKind;

/* UTF-8 text with its length. Inputs may hold NUL; `data` may be NULL only when
 * `len` is 0. Outputs are borrowed from their parent and NOT NUL-terminated. */
typedef struct RLMeshStr {
  const char* data;
  size_t len;
} RLMeshStr;

/* Wrap a NUL-terminated string (NULL gives the empty text). */
static inline RLMeshStr rlmesh_str(const char* s) {
  RLMeshStr out;
  size_t len = 0;
  if (s != NULL) {
    while (s[len] != '\0') {
      ++len;
    }
  }
  out.data = s;
  out.len = len;
  return out;
}

typedef enum RLMeshDevice { RLMESH_DEVICE_INVALID = 0, RLMESH_DEVICE_CPU = 1 } RLMeshDevice;
RLMESH_API const char* rlmesh_device_str(RLMeshDevice device);

/* Opaque immutable tensor. Construction copies; clone and reshape share;
 * copy creates independent storage. Strides are in bytes. */
typedef struct RLMeshTensor RLMeshTensor;
RLMESH_API RLMeshStatus rlmesh_tensor_new(const void* buffer, size_t buffer_len,
                                          const size_t* shape, size_t shape_len, RLMeshDType dtype,
                                          RLMeshTensor** out);
RLMESH_API RLMeshTensor* rlmesh_tensor_clone(const RLMeshTensor* tensor);
RLMESH_API void rlmesh_tensor_free(RLMeshTensor* tensor);
RLMESH_API RLMeshDType rlmesh_tensor_dtype(const RLMeshTensor* tensor);
RLMESH_API RLMeshDevice rlmesh_tensor_device(const RLMeshTensor* tensor);
RLMESH_API RLMeshStatus rlmesh_tensor_shape(const RLMeshTensor* tensor, size_t* out,
                                            size_t capacity, size_t* out_len);
RLMESH_API RLMeshStatus rlmesh_tensor_strides(const RLMeshTensor* tensor, size_t* out,
                                              size_t capacity, size_t* out_len);
RLMESH_API RLMeshStatus rlmesh_tensor_ndim(const RLMeshTensor* tensor, size_t* out);
RLMESH_API RLMeshStatus rlmesh_tensor_size(const RLMeshTensor* tensor, size_t* out);
RLMESH_API RLMeshStatus rlmesh_tensor_nbytes(const RLMeshTensor* tensor, size_t* out);
RLMESH_API RLMeshStatus rlmesh_tensor_buffer(const RLMeshTensor* tensor, const void** out_data,
                                             size_t* out_len);
RLMESH_API bool rlmesh_tensor_is_contiguous(const RLMeshTensor* tensor);
RLMESH_API RLMeshStatus rlmesh_tensor_reshape(const RLMeshTensor* tensor, const int64_t* shape,
                                              size_t shape_len, RLMeshTensor** out);
RLMESH_API RLMeshStatus rlmesh_tensor_copy(const RLMeshTensor* tensor, RLMeshTensor** out);
RLMESH_API RLMeshStatus rlmesh_tensor_tobytes(const RLMeshTensor* tensor, struct RLMeshBytes* out);
RLMESH_API RLMeshStatus rlmesh_tensor_repr(const RLMeshTensor* tensor, struct RLMeshBytes* out);

/* DLPack 1.x, versioned descriptors only. Options: NULL = INIT; struct_size below
 * MIN_SIZE is refused; reserved/unknown bytes must be zero. copy=false exports shared
 * read-only storage; copy=true owns writable storage. dl_device, when present, must be
 * (kDLCPU, 0). No implicit padding. */
typedef struct RLMeshToDlpackOptions {
  size_t struct_size;
  bool copy;
  bool has_dl_device;
  uint16_t _reserved0;
  int32_t dl_device_type;
  int32_t dl_device_id;
  uint32_t _reserved1;
} RLMeshToDlpackOptions;
#define RLMESH_TO_DLPACK_OPTIONS_INIT {sizeof(RLMeshToDlpackOptions), false, false, 0, 0, 0, 0}
#define RLMESH_TO_DLPACK_OPTIONS_MIN_SIZE sizeof(RLMeshToDlpackOptions)
/* obj must be exclusively owned, with live readable shape/strides and CPU data
 * for its entire described layout. Import copies, then calls obj->deleter once
 * on success (if non-NULL). On error C still owns obj. A non-NULL out is required
 * and is set to NULL on error, including invalid descriptors. */
RLMESH_API RLMeshStatus rlmesh_tensor_from_dlpack(struct DLManagedTensorVersioned* obj,
                                                  RLMeshTensor** out);
/* On success *out owns the descriptor, its layout and storage, even after tensor
 * is freed. The caller releases it once through (*out)->deleter(*out). On error
 * *out is NULL. Never free a DLPack descriptor with rlmesh_tensor_free. */
RLMESH_API RLMeshStatus rlmesh_tensor_to_dlpack(const RLMeshTensor* tensor,
                                                const RLMeshToDlpackOptions* options,
                                                struct DLManagedTensorVersioned** out);
RLMESH_API RLMeshStatus rlmesh_tensor_dlpack_device(const RLMeshTensor* tensor, int32_t* out_type,
                                                    int32_t* out_id);

/* Core Value, Metadata and InfoDict. Handles are immutable; clones share.
 * A dict preserves insertion order, replacing duplicate keys in place.
 * Composite constructors retain children: callers still free their handles.
 * Borrowed reads live as long as the value. Missing keys/indices succeed with
 * NULL (or RLMeshStr {NULL, 0}); a present empty string has non-NULL data.
 * A read of the wrong kind returns RLMESH_ERR_TYPE. */
typedef struct RLMeshValue RLMeshValue;
typedef enum RLMeshValueKind {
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
  RLMESH_VALUE_DICT = 10
} RLMeshValueKind;
RLMESH_API RLMeshValueKind rlmesh_value_kind(const RLMeshValue* value);
RLMESH_API RLMeshValue* rlmesh_value_clone(const RLMeshValue* value);
RLMESH_API bool rlmesh_value_equals(const RLMeshValue* a, const RLMeshValue* b);
RLMESH_API void rlmesh_value_free(RLMeshValue* value);
RLMESH_API RLMeshStatus rlmesh_value_none(RLMeshValue** out);
RLMESH_API RLMeshStatus rlmesh_value_bool(bool v, RLMeshValue** out);
RLMESH_API RLMeshStatus rlmesh_value_int(int64_t v, RLMeshValue** out);
RLMESH_API RLMeshStatus rlmesh_value_float(double v, RLMeshValue** out);
RLMESH_API RLMeshStatus rlmesh_value_text(RLMeshStr v, RLMeshValue** out);
RLMESH_API RLMeshStatus rlmesh_value_bytes(const uint8_t* data, size_t len, RLMeshValue** out);
RLMESH_API RLMeshStatus rlmesh_value_tensor(const RLMeshTensor* tensor, RLMeshValue** out);
RLMESH_API RLMeshStatus rlmesh_value_list(RLMeshValue* const* items, size_t n, RLMeshValue** out);
RLMESH_API RLMeshStatus rlmesh_value_tuple(RLMeshValue* const* items, size_t n, RLMeshValue** out);
RLMESH_API RLMeshStatus rlmesh_value_dict(const RLMeshStr* keys, RLMeshValue* const* values,
                                          size_t n, RLMeshValue** out);
RLMESH_API RLMeshStatus rlmesh_value_as_bool(const RLMeshValue* value, bool* out);
RLMESH_API RLMeshStatus rlmesh_value_as_int(const RLMeshValue* value, int64_t* out);
RLMESH_API RLMeshStatus rlmesh_value_as_float(const RLMeshValue* value, double* out);
RLMESH_API RLMeshStatus rlmesh_value_as_text(const RLMeshValue* value, RLMeshStr* out);
RLMESH_API RLMeshStatus rlmesh_value_as_bytes(const RLMeshValue* value, const uint8_t** out_data,
                                              size_t* out_len);
/* Unlike other reads, as_tensor returns an owned shared reference. */
RLMESH_API RLMeshStatus rlmesh_value_as_tensor(const RLMeshValue* value, RLMeshTensor** out);
RLMESH_API RLMeshStatus rlmesh_value_len(const RLMeshValue* value, size_t* out);
RLMESH_API RLMeshStatus rlmesh_value_get(const RLMeshValue* value, size_t i,
                                         const RLMeshValue** out);
RLMESH_API RLMeshStatus rlmesh_value_dict_key_at(const RLMeshValue* value, size_t i,
                                                 RLMeshStr* out);
RLMESH_API RLMeshStatus rlmesh_value_dict_value_at(const RLMeshValue* value, size_t i,
                                                   const RLMeshValue** out);
RLMESH_API RLMeshStatus rlmesh_value_dict_get(const RLMeshValue* value, RLMeshStr key,
                                              const RLMeshValue** out);
/* The value as text for people, in JSON's words; a tensor is summarized. */
RLMESH_API RLMeshStatus rlmesh_value_repr(const RLMeshValue* value, struct RLMeshBytes* out);
/* A tensor value from an array, and back. `data` holds the elements of `shape`, row-major.
 * read_array fills `data` with the `count` elements of a tensor value; another dtype or count is
 * RLMESH_ERR_TYPE. Both copy. */
RLMESH_API RLMeshStatus rlmesh_value_array(const void* data, RLMeshDType dtype,
                                           const int64_t* shape, size_t shape_len,
                                           RLMeshValue** out);
RLMESH_API RLMeshStatus rlmesh_value_read_array(const RLMeshValue* value, RLMeshDType dtype,
                                                void* data, size_t count);

/* ---- spaces + contract ------------------------------------------------- */

typedef struct RLMeshSpaceSpec RLMeshSpaceSpec;
typedef struct RLMeshEnvContract RLMeshEnvContract;

RLMESH_API const RLMeshSpaceSpec* rlmesh_env_contract_observation_space(
    const RLMeshEnvContract* contract);
RLMESH_API const RLMeshSpaceSpec* rlmesh_env_contract_action_space(
    const RLMeshEnvContract* contract);
/* How the server restarts a finished lane. */
typedef enum RLMeshAutoresetMode {
  RLMESH_AUTORESET_MODE_INVALID = 0,
  RLMESH_AUTORESET_MODE_NEXT_STEP = 1, /* "NextStep": the env's next step resets it */
  RLMESH_AUTORESET_MODE_SAME_STEP = 2, /* "SameStep": the step that ends it resets it */
  RLMESH_AUTORESET_MODE_DISABLED = 3   /* "Disabled": reset it yourself */
} RLMeshAutoresetMode;
/* The canonical spelling ("NextStep"), static; NULL for INVALID or an unknown value. */
RLMESH_API const char* rlmesh_autoreset_mode_str(RLMeshAutoresetMode mode);
/* INVALID for a NULL contract. */
RLMESH_API RLMeshAutoresetMode
rlmesh_env_contract_autoreset_mode(const RLMeshEnvContract* contract);
RLMESH_API uint64_t rlmesh_env_contract_num_envs(const RLMeshEnvContract* contract);

/* The full immutable contract surface. Borrowed spaces/metadata stay valid
 * while any contract reference lives. Text outputs are owned RLMeshBytes. */
RLMESH_API RLMeshStatus rlmesh_env_contract_id(const RLMeshEnvContract* contract,
                                               struct RLMeshBytes* out);
RLMESH_API RLMeshStatus rlmesh_env_contract_render_mode(const RLMeshEnvContract* contract,
                                                        bool* out_has, struct RLMeshBytes* out);
RLMESH_API const RLMeshValue* rlmesh_env_contract_metadata(const RLMeshEnvContract* contract);
RLMESH_API RLMeshEnvContract* rlmesh_env_contract_clone(const RLMeshEnvContract* contract);
RLMESH_API void rlmesh_env_contract_free(RLMeshEnvContract* contract);
RLMESH_API RLMeshStatus rlmesh_env_contract_to_dict(const RLMeshEnvContract* contract,
                                                    RLMeshValue** out);
RLMESH_API RLMeshStatus rlmesh_env_contract_repr(const RLMeshEnvContract* contract,
                                                 struct RLMeshBytes* out);
/* Typed reset options; NULL options/lane mean None. */
RLMESH_API RLMeshStatus rlmesh_trial_index(const RLMeshValue* options, const size_t* lane,
                                           bool* out_has, int64_t* out);

/* Free an owned immutable spec; NULL is a no-op. */
RLMESH_API void rlmesh_space_spec_free(RLMeshSpaceSpec* spec);

/* ---- bytes -------------------------------------------------------------- */

/* An owned buffer produced by the capi (its `cap` lets the capi reclaim the
 * allocation). Free with rlmesh_bytes_free. An EMPTY buffer is normalized to
 * `{NULL, 0, 0}` — `data` is never a non-NULL zero-length pointer, so a
 * consumer may branch on `data` as well as on `len` — and rlmesh_bytes_free
 * accepts that form. */
typedef struct RLMeshBytes {
  uint8_t* data;
  size_t len;
  size_t cap;
} RLMeshBytes;

RLMESH_API void rlmesh_bytes_free(RLMeshBytes bytes);

/* ---- spaces ------------------------------------------------------------ */

/* How a Box stores its bounds. */
typedef enum RLMeshBoundsKind {
  RLMESH_BOUNDS_KIND_INVALID = 0,
  RLMESH_BOUNDS_KIND_UNBOUNDED = 1,
  RLMESH_BOUNDS_KIND_UNIFORM = 2,
  RLMESH_BOUNDS_KIND_ELEMENTWISE = 3,
  RLMESH_BOUNDS_KIND_TYPED_UNIFORM = 4,
  RLMESH_BOUNDS_KIND_TYPED_ELEMENTWISE = 5
} RLMeshBoundsKind;

/* The canonical spellings ("multi_binary", "typed_uniform"), static storage; NULL for an
 * unknown value (and for RLMESH_BOUNDS_KIND_INVALID). */
RLMESH_API const char* rlmesh_space_kind_str(RLMeshSpaceKind kind);
RLMESH_API const char* rlmesh_bounds_kind_str(RLMeshBoundsKind kind);

/* One Box bound, exact in its domain: read `value` per `type_`. INVALID is
 * refused on input. Build one with the rlmesh_bound_* helpers. */
typedef enum RLMeshBoundType {
  RLMESH_BOUND_TYPE_INVALID = 0,
  RLMESH_BOUND_TYPE_BOOL = 1,
  RLMESH_BOUND_TYPE_INT = 2,
  RLMESH_BOUND_TYPE_UINT = 3,
  RLMESH_BOUND_TYPE_FLOAT = 4
} RLMeshBoundType;

typedef struct RLMeshBound {
  RLMeshBoundType type_;
  union {
    bool b;
    int64_t i;
    uint64_t u;
    double f; /* infinite bounds are allowed; NaN is refused */
  } value;
} RLMeshBound;

static inline RLMeshBound rlmesh_bound_bool(bool v) {
  RLMeshBound out;
  out.value.u = 0;
  out.type_ = RLMESH_BOUND_TYPE_BOOL;
  out.value.b = v;
  return out;
}
static inline RLMeshBound rlmesh_bound_int(int64_t v) {
  RLMeshBound out;
  out.type_ = RLMESH_BOUND_TYPE_INT;
  out.value.i = v;
  return out;
}
static inline RLMeshBound rlmesh_bound_uint(uint64_t v) {
  RLMeshBound out;
  out.type_ = RLMESH_BOUND_TYPE_UINT;
  out.value.u = v;
  return out;
}
static inline RLMeshBound rlmesh_bound_float(double v) {
  RLMeshBound out;
  out.type_ = RLMESH_BOUND_TYPE_FLOAT;
  out.value.f = v;
  return out;
}

/* A space: a spec plus its sampler. RLMeshBox, RLMeshDiscrete and RLMeshDict
 * are the same handle (pass a Dict to rlmesh_space_* without a cast); clone and
 * free every kind with rlmesh_space_clone / rlmesh_space_free. A typed accessor
 * (rlmesh_box_low, rlmesh_discrete_n, rlmesh_dict_get, ...) on a handle of
 * another kind returns RLMESH_ERR_TYPE; check rlmesh_space_kind first. */
typedef struct RLMeshSpace RLMeshSpace;
typedef RLMeshSpace RLMeshBox;
typedef RLMeshSpace RLMeshDiscrete;
typedef RLMeshSpace RLMeshDict;

/* Buffer rule for every (out, capacity, out_len) call below: *out_len always gets
 * the full length; out == NULL with capacity == 0 is a length query (RLMESH_OK); a
 * short capacity returns RLMESH_ERR_INVALID_ARGUMENT and writes nothing. */

/* SpaceSpec: immutable data. An owned copy is freed with rlmesh_space_spec_free. */
RLMESH_API RLMeshSpaceSpec* rlmesh_space_spec_clone(const RLMeshSpaceSpec* spec);
RLMESH_API RLMeshSpaceKind rlmesh_space_spec_kind(const RLMeshSpaceSpec* spec);
RLMESH_API RLMeshStatus rlmesh_space_spec_shape(const RLMeshSpaceSpec* spec, int64_t* out,
                                                size_t capacity, size_t* out_len);
/* A Dict reads RLMESH_DTYPE_FLOAT32; INVALID for NULL. */
RLMESH_API RLMeshDType rlmesh_space_spec_dtype(const RLMeshSpaceSpec* spec);
/* A fresh space with its own sampler; never fails for a valid spec. */
RLMESH_API RLMeshStatus rlmesh_space_spec_to_space(const RLMeshSpaceSpec* spec, RLMeshSpace** out);
/* Gymnasium-style text; free with rlmesh_bytes_free. */
RLMESH_API RLMeshStatus rlmesh_space_spec_repr(const RLMeshSpaceSpec* spec, RLMeshBytes* out);

/* Space(spec), clone (shares the sampler), free. Free an owned spec with
 * rlmesh_space_spec_free; the two opaque handle types are distinct. */
RLMESH_API RLMeshStatus rlmesh_space_new(const RLMeshSpaceSpec* spec, RLMeshSpace** out);
RLMESH_API RLMeshSpace* rlmesh_space_clone(const RLMeshSpace* space);
RLMESH_API void rlmesh_space_free(RLMeshSpace* space);
/* The space's spec, borrowed while any handle sharing the space lives. */
RLMESH_API const RLMeshSpaceSpec* rlmesh_space_spec(const RLMeshSpace* space);
RLMESH_API RLMeshSpaceKind rlmesh_space_kind(const RLMeshSpace* space);
RLMESH_API RLMeshStatus rlmesh_space_shape(const RLMeshSpace* space, int64_t* out, size_t capacity,
                                           size_t* out_len);
/* seed(seed): `seed` NULL draws one from OS entropy; the seed applied goes to
 * *out_seed (may be NULL). Restarts this space's stream only (a Dict's children
 * keep their own). */
RLMESH_API RLMeshStatus rlmesh_space_seed(const RLMeshSpace* space, const uint64_t* seed,
                                          uint64_t* out_seed);
/* An owned value; free with rlmesh_value_free. */
RLMESH_API RLMeshStatus rlmesh_space_sample(const RLMeshSpace* space, RLMeshValue** out);
/* Membership; never fails (false for NULL). */
RLMESH_API bool rlmesh_space_contains(const RLMeshSpace* space, const RLMeshValue* value);
/* Compare normalized specs; a Dict's key order does not matter. */
RLMESH_API bool rlmesh_space_equals(const RLMeshSpace* a, const RLMeshSpace* b);
RLMESH_API RLMeshStatus rlmesh_space_repr(const RLMeshSpace* space, RLMeshBytes* out);

/* Box(low, high, shape, dtype). (-inf, inf) is unbounded for any dtype; on an
 * integer or bool dtype finite bounds are stored exactly and must be whole
 * numbers (0.5 is RLMESH_ERR_INVALID_ARGUMENT); NaN is refused. */
typedef struct RLMeshBoxOptions {
  size_t struct_size;
  RLMeshDType dtype; /* RLMESH_DTYPE_FLOAT32 */
  uint32_t _reserved;
} RLMeshBoxOptions;
#define RLMESH_BOX_OPTIONS_INIT {sizeof(RLMeshBoxOptions), RLMESH_DTYPE_FLOAT32, 0}
#define RLMESH_BOX_OPTIONS_MIN_SIZE (offsetof(RLMeshBoxOptions, _reserved) + sizeof(uint32_t))

RLMESH_API RLMeshStatus rlmesh_box_new(RLMeshBound low, RLMeshBound high, const int64_t* shape,
                                       size_t shape_len,
                                       const RLMeshBoxOptions* options /* NULL = INIT */,
                                       RLMeshBox** out);
/* low / high: each entry's type_ is the domain it is stored in (BOOL, UINT or
 * INT for integer bounds, FLOAT otherwise). Whether a bound is None, uniform or
 * per element comes from rlmesh_box_bounds_kind, never from the entry count. */
RLMESH_API RLMeshStatus rlmesh_box_low(const RLMeshBox* box, RLMeshBound* out, size_t capacity,
                                       size_t* out_len);
RLMESH_API RLMeshStatus rlmesh_box_high(const RLMeshBox* box, RLMeshBound* out, size_t capacity,
                                        size_t* out_len);
/* *out_has is false when the spec carries no bounds. */
RLMESH_API RLMeshStatus rlmesh_box_bounds_kind(const RLMeshBox* box, bool* out_has,
                                               RLMeshBoundsKind* out);
/* C-only extra: a Box with one bound pair per element (`bounds_len` must equal
 * the shape's element count). */
RLMESH_API RLMeshStatus rlmesh_ext_box_elementwise_new(const RLMeshBound* low,
                                                       const RLMeshBound* high, size_t bounds_len,
                                                       const int64_t* shape, size_t shape_len,
                                                       const RLMeshBoxOptions* options,
                                                       RLMeshBox** out);

/* Discrete(n, start, dtype): dtype is any integer one. */
typedef struct RLMeshDiscreteOptions {
  size_t struct_size;
  int64_t start;     /* 0 */
  RLMeshDType dtype; /* RLMESH_DTYPE_INT64 */
  uint32_t _reserved;
} RLMeshDiscreteOptions;
#define RLMESH_DISCRETE_OPTIONS_INIT {sizeof(RLMeshDiscreteOptions), 0, RLMESH_DTYPE_INT64, 0}
#define RLMESH_DISCRETE_OPTIONS_MIN_SIZE \
  (offsetof(RLMeshDiscreteOptions, _reserved) + sizeof(uint32_t))

RLMESH_API RLMeshStatus rlmesh_discrete_new(int64_t n,
                                            const RLMeshDiscreteOptions* options /* NULL = INIT */,
                                            RLMeshDiscrete** out);
RLMESH_API RLMeshStatus rlmesh_discrete_n(const RLMeshDiscrete* space, int64_t* out);
RLMESH_API RLMeshStatus rlmesh_discrete_start(const RLMeshDiscrete* space, int64_t* out);

/* Dict(spaces): copies each spec into a fresh child space; the keys sort at
 * construction. Duplicate or empty keys are RLMESH_ERR_INVALID_ARGUMENT. Lend a space's
 * spec with rlmesh_space_spec(). */
RLMESH_API RLMeshStatus rlmesh_dict_new(const RLMeshStr* spaces_keys,
                                        const RLMeshSpaceSpec* const* spaces, size_t spaces_len,
                                        RLMeshDict** out);
RLMESH_API RLMeshStatus rlmesh_dict_len(const RLMeshDict* dict, size_t* out);
/* In key order; both borrowed while any handle sharing the Dict lives. A
 * child is the same space (and sampler) on every read. An index past the end
 * reads as absent: RLMESH_OK with *out = {NULL, 0} / NULL (a present key's
 * `data` is never NULL). */
RLMESH_API RLMeshStatus rlmesh_dict_key_at(const RLMeshDict* dict, size_t i, RLMeshStr* out);
RLMESH_API RLMeshStatus rlmesh_dict_value_at(const RLMeshDict* dict, size_t i,
                                             const RLMeshSpace** out);
/* d[key], borrowed; *out = NULL (and RLMESH_OK) when absent. */
RLMESH_API RLMeshStatus rlmesh_dict_get(const RLMeshDict* dict, RLMeshStr key,
                                        const RLMeshSpace** out);

/* Experimental spaces. Handles follow the same clone/free rules as Space. */
RLMESH_API RLMeshStatus rlmesh_multi_binary_new(const int64_t* shape, size_t shape_len,
                                                RLMeshSpace** out);
RLMESH_API RLMeshStatus rlmesh_multi_discrete_new(const int64_t* nvec, size_t nvec_len,
                                                  RLMeshDType dtype, RLMeshSpace** out);
RLMESH_API RLMeshStatus rlmesh_text_new(int64_t max_length, int64_t min_length, const char* charset,
                                        RLMeshSpace** out);
RLMESH_API RLMeshStatus rlmesh_tuple_new(const RLMeshSpaceSpec* const* spaces, size_t spaces_len,
                                         RLMeshSpace** out);
RLMESH_API RLMeshStatus rlmesh_multi_discrete_nvec(const RLMeshSpace* space, int64_t* out,
                                                   size_t capacity, size_t* out_len);
RLMESH_API RLMeshStatus rlmesh_text_limits(const RLMeshSpace* space, int64_t* out_min_length,
                                           int64_t* out_max_length, RLMeshStr* out_charset);
RLMESH_API RLMeshStatus rlmesh_tuple_len(const RLMeshSpace* space, size_t* out);
RLMESH_API RLMeshStatus rlmesh_tuple_get(const RLMeshSpace* space, size_t index, RLMeshSpace** out);

typedef struct RLMeshEnv RLMeshEnv;
typedef struct RLMeshVectorEnv RLMeshVectorEnv;
/* Adapters: env tags and a model spec as opaque handles, and the adapter they resolve to. */
typedef struct RLMeshAdvisory RLMeshAdvisory;
typedef struct RLMeshTagOptions RLMeshTagOptions;
typedef struct RLMeshResolveOptions RLMeshResolveOptions;
typedef struct RLMeshObsTransform RLMeshObsTransform;
typedef struct RLMeshModelSpec RLMeshModelSpec;
typedef struct RLMeshEnvTags RLMeshEnvTags;
typedef struct RLMeshAdapter RLMeshAdapter;
typedef enum RLMeshAdvisorySeverity {
  RLMESH_ADVISORY_SEVERITY_INVALID = 0,
  RLMESH_ADVISORY_SEVERITY_INFO = 1,
  RLMESH_ADVISORY_SEVERITY_CAUTION = 2
} RLMeshAdvisorySeverity;
RLMESH_API const char* rlmesh_advisory_severity_str(RLMeshAdvisorySeverity value);
struct RLMeshAdvisory {
  size_t struct_size;
  RLMeshAdvisorySeverity severity;
  uint32_t _reserved;
  const char* message;
};
#define RLMESH_ADVISORY_INIT {sizeof(RLMeshAdvisory), (RLMeshAdvisorySeverity)0, 0, NULL}
#define RLMESH_ADVISORY_MIN_SIZE sizeof(RLMeshAdvisory)
struct RLMeshTagOptions {
  size_t struct_size;
  bool validate;
  uint8_t _reserved0;
  uint16_t _reserved1;
  uint32_t _reserved2;
};
#define RLMESH_TAG_OPTIONS_INIT {sizeof(RLMeshTagOptions), true, 0, 0, 0}
#define RLMESH_TAG_OPTIONS_MIN_SIZE sizeof(RLMeshTagOptions)
struct RLMeshResolveOptions {
  size_t struct_size;
  bool trust_entrypoints;
  bool check_inverse;
  uint16_t _reserved0;
  uint32_t _reserved1;
};
#define RLMESH_RESOLVE_OPTIONS_INIT {sizeof(RLMeshResolveOptions), 0, true, 0, 0}
#define RLMESH_RESOLVE_OPTIONS_MIN_SIZE sizeof(RLMeshResolveOptions)

#define RLMESH_ADAPTERS_IMAGE_PRIMARY "image/primary"
#define RLMESH_ADAPTERS_IMAGE_SECONDARY "image/secondary"
#define RLMESH_ADAPTERS_INSTRUCTION "text/instruction"
#define RLMESH_ADAPTERS_JOINT_POS "proprio/joint_pos"
#define RLMESH_ADAPTERS_JOINT_VEL "proprio/joint_vel"
#define RLMESH_ADAPTERS_ACTION_JOINT_POS "action/joint_pos"
#define RLMESH_ADAPTERS_ACTION_JOINT_VEL "action/joint_vel"
#define RLMESH_ADAPTERS_IMAGE_WRIST "image/wrist"
#define RLMESH_ADAPTERS_EEF_POS "proprio/eef_pos"
#define RLMESH_ADAPTERS_EEF_ROT "proprio/eef_rot"
#define RLMESH_ADAPTERS_GRIPPER_POS "proprio/gripper"
#define RLMESH_ADAPTERS_EEF_WRENCH "proprio/eef_wrench"
#define RLMESH_ADAPTERS_ACTION_DELTA_POS "action/delta_eef_pos"
#define RLMESH_ADAPTERS_ACTION_DELTA_ROT "action/delta_eef_rot"
#define RLMESH_ADAPTERS_ACTION_GRIPPER "action/gripper"
#define RLMESH_ADAPTERS_ACTION_EEF_POS "action/eef_pos"
#define RLMESH_ADAPTERS_ACTION_EEF_ROT "action/eef_rot"
#define RLMESH_ADAPTERS_BASE_ANG_VEL "proprio/base_ang_vel"
#define RLMESH_ADAPTERS_BASE_ROT "proprio/base_rot"
#define RLMESH_ADAPTERS_COMMAND_BASE_VEL "command/base_vel"
#define RLMESH_ADAPTERS_LEFT_ARM "left_arm"
#define RLMESH_ADAPTERS_RIGHT_ARM "right_arm"
#define RLMESH_ADAPTERS_HEAD "head"
#define RLMESH_ADAPTERS_TORSO "torso"
#define RLMESH_ADAPTERS_BASE "base"
#define RLMESH_ADAPTERS_LEFT_LEG "left_leg"
#define RLMESH_ADAPTERS_RIGHT_LEG "right_leg"
#define RLMESH_ADAPTERS_ENV_METADATA_KEY "rlmesh.adapters.v1.env_tags"
#define RLMESH_ADAPTERS_MODEL_METADATA_KEY "rlmesh.adapters.v1.model_spec"
#define RLMESH_ADAPTERS_ENV_BRANCH_METADATA_KEY "rlmesh.adapters.v1.env_branch"
RLMESH_API RLMeshModelSpec* rlmesh_model_spec_clone(const RLMeshModelSpec* value);
RLMESH_API void rlmesh_model_spec_free(RLMeshModelSpec* value);
RLMESH_API bool rlmesh_model_spec_equals(const RLMeshModelSpec* a, const RLMeshModelSpec* b);
RLMESH_API RLMeshStatus rlmesh_model_spec_to_json(const RLMeshModelSpec* value, RLMeshBytes* out);
RLMESH_API RLMeshStatus rlmesh_model_spec_to_dict(const RLMeshModelSpec* value, RLMeshValue** out);
RLMESH_API RLMeshStatus rlmesh_model_spec_from_dict(const RLMeshValue* data, RLMeshModelSpec** out);
RLMESH_API RLMeshStatus rlmesh_model_spec_from_json(const char* payload, RLMeshModelSpec** out);
RLMESH_API RLMeshEnvTags* rlmesh_env_tags_clone(const RLMeshEnvTags* value);
RLMESH_API void rlmesh_env_tags_free(RLMeshEnvTags* value);
RLMESH_API bool rlmesh_env_tags_equals(const RLMeshEnvTags* a, const RLMeshEnvTags* b);
RLMESH_API RLMeshStatus rlmesh_env_tags_to_json(const RLMeshEnvTags* value, RLMeshBytes* out);
RLMESH_API RLMeshStatus rlmesh_env_tags_to_dict(const RLMeshEnvTags* value, RLMeshValue** out);
RLMESH_API RLMeshStatus rlmesh_env_tags_from_dict(const RLMeshValue* data, RLMeshEnvTags** out);
RLMESH_API RLMeshStatus rlmesh_env_tags_from_json(const char* payload, RLMeshEnvTags** out);

/* ---- env tags and model specs as structs --------------------------------- */

/* clang-format off */
/* Describe an env's tags or a model's spec with designated initializers. NULL, 0 and UNSET leave a
 * field at its default, so a number for which 0 means something is a pointer: RLMESH_NUMBER(0.5),
 * RLMESH_RANGE(-1, 1). The macros build C99 compound literals. At file scope they last for the
 * whole program; inside a function they last until the end of the block, so do not return a
 * description. The constructors copy everything they are given. A C++ program uses rlmesh.hpp.
 *
 *   static const RLMeshEnvTagsDesc TAGS = {
 *       .struct_size = sizeof(RLMeshEnvTagsDesc),
 *       .observation = RLMESH_DICT(
 *           {"camera", RLMESH_IMAGE_TAG(.role = RLMESH_ADAPTERS_IMAGE_PRIMARY)},
 *           {"pos", RLMESH_STATE_TAG(.role = RLMESH_ADAPTERS_EEF_POS,
 *                                    .frame = RLMESH_FRAME_WORLD)}),
 *       .action = RLMESH_ACTUATORS(
 *           RLMESH_ACTUATOR(.role = RLMESH_ADAPTERS_ACTION_DELTA_POS, .dim = 3),
 *           RLMESH_ACTUATOR(.role = RLMESH_ADAPTERS_ACTION_GRIPPER, .dim = 1,
 *                           .range = RLMESH_RANGE(-1, 1)))};
 *
 * `extra` holds a JSON object of fields this header does not have. A mistake is named by its path:
 * "observation.pos: missing field `role`". */
/* clang-format on */

/* A rotation's packing. GRAVITY_XYZ is for observations only. */
typedef enum RLMeshRotationEncoding {
  RLMESH_ROTATION_UNSET = 0,
  RLMESH_ROTATION_QUAT_XYZW = 1,
  RLMESH_ROTATION_QUAT_WXYZ = 2,
  RLMESH_ROTATION_AXIS_ANGLE = 3,
  RLMESH_ROTATION_ROT6D = 4,
  RLMESH_ROTATION_ROT6D_ROWMAJOR = 5,
  RLMESH_ROTATION_EULER_XYZ = 6,
  RLMESH_ROTATION_GRAVITY_XYZ = 7
} RLMeshRotationEncoding;
typedef enum RLMeshFrame {
  RLMESH_FRAME_UNSET = 0,
  RLMESH_FRAME_WORLD = 1,
  RLMESH_FRAME_ROBOT_BASE = 2,
  RLMESH_FRAME_TOOL = 3
} RLMeshFrame;
typedef enum RLMeshReference {
  RLMESH_REFERENCE_UNSET = 0,
  RLMESH_REFERENCE_CURRENT = 1,
  RLMESH_REFERENCE_TARGET = 2
} RLMeshReference;
typedef enum RLMeshProvenance {
  RLMESH_PROVENANCE_UNSET = 0,
  RLMESH_PROVENANCE_SENSED = 1,
  RLMESH_PROVENANCE_ESTIMATED = 2,
  RLMESH_PROVENANCE_PRIVILEGED = 3
} RLMeshProvenance;
/* What a larger gripper value does. */
typedef enum RLMeshPolarity {
  RLMESH_POLARITY_UNSET = 0,
  RLMESH_POLARITY_OPEN = 1,
  RLMESH_POLARITY_CLOSE = 2
} RLMeshPolarity;
typedef enum RLMeshImageLayout {
  RLMESH_LAYOUT_UNSET = 0,
  RLMESH_LAYOUT_HWC = 1,
  RLMESH_LAYOUT_CHW = 2
} RLMeshImageLayout;
typedef enum RLMeshResample {
  RLMESH_RESAMPLE_UNSET = 0,
  RLMESH_RESAMPLE_BILINEAR = 1,
  RLMESH_RESAMPLE_BILINEAR_AA = 2,
  RLMESH_RESAMPLE_BICUBIC_AA = 3,
  RLMESH_RESAMPLE_LANCZOS3_AA = 4,
  RLMESH_RESAMPLE_AREA = 5
} RLMeshResample;
typedef enum RLMeshFitMode {
  RLMESH_FIT_UNSET = 0,
  RLMESH_FIT_STRETCH = 1,
  RLMESH_FIT_CROP = 2,
  RLMESH_FIT_PAD = 3
} RLMeshFitMode;
typedef enum RLMeshCropMode {
  RLMESH_CROP_UNSET = 0,
  RLMESH_CROP_ZOOM = 1,
  RLMESH_CROP_SLICE = 2
} RLMeshCropMode;
typedef enum RLMeshChannelOrder {
  RLMESH_ORDER_UNSET = 0,
  RLMESH_ORDER_RGB = 1,
  RLMESH_ORDER_BGR = 2
} RLMeshChannelOrder;
typedef enum RLMeshStackPad {
  RLMESH_STACK_PAD_UNSET = 0,
  RLMESH_STACK_PAD_FIRST = 1,
  RLMESH_STACK_PAD_BLACK = 2
} RLMeshStackPad;
typedef enum RLMeshStateContainer {
  RLMESH_STATE_AS_UNSET = 0,
  RLMESH_STATE_AS_ARRAY = 1,
  RLMESH_STATE_AS_LIST = 2
} RLMeshStateContainer;
typedef enum RLMeshTextContainer {
  RLMESH_TEXT_AS_UNSET = 0,
  RLMESH_TEXT_AS_STR = 1,
  RLMESH_TEXT_AS_LIST = 2
} RLMeshTextContainer;
typedef enum RLMeshPartSource {
  RLMESH_SOURCE_UNSET = 0,
  RLMESH_SOURCE_OBSERVATION = 1,
  RLMESH_SOURCE_ACTION = 2
} RLMeshPartSource;
/* A lossy fit a model accepts. */
typedef enum RLMeshProjection {
  RLMESH_ALLOW_UNSET = 0,
  RLMESH_ALLOW_DROP_ACTION = 1,
  RLMESH_ALLOW_SELECT_STATE = 2,
  RLMESH_ALLOW_REBIND_CAMERA = 3,
  RLMESH_ALLOW_FLIP_GRIPPER = 4,
  RLMESH_ALLOW_CONVERT_UNITS = 5,
  RLMESH_ALLOW_CHANGE_RATE = 6
} RLMeshProjection;

/* A rotation packing of your own: "module:function" entrypoints convert it from and to `base`. */
typedef struct RLMeshCustomEncoding {
  RLMeshRotationEncoding base;
  const char* name;
  const char* from_base;
  const char* to_base;
} RLMeshCustomEncoding;
/* A rotation and as many values as its encoding has. */
typedef struct RLMeshRotation {
  RLMeshRotationEncoding encoding;
  double value[6];
} RLMeshRotation;

/* What an env observes. */
typedef struct RLMeshImageTag {
  size_t struct_size;
  const char* role;
  const char* part;
  RLMeshImageLayout layout; /* HWC */
  bool upside_down;
  const char* extra;
} RLMeshImageTag;
typedef struct RLMeshStateTag {
  size_t struct_size;
  const char* role;
  RLMeshRotationEncoding encoding;
  RLMeshFrame frame;
  const double* range; /* low, high */
  const char* part;
  RLMeshProvenance provenance;
  RLMeshPolarity polarity;
  double unit;               /* the SI size of one unit */
  const char* const* labels; /* one per element */
  size_t labels_len;
  const char* extra;
} RLMeshStateTag;
/* One run of elements in a flat vector. No role skips it. */
typedef struct RLMeshField {
  size_t struct_size;
  const char* role;
  uint32_t dim;
  RLMeshRotationEncoding encoding;
  RLMeshFrame frame;
  const double* range; /* low, high */
  const char* part;
  RLMeshProvenance provenance;
  RLMeshPolarity polarity;
  double unit;               /* the SI size of one unit */
  const char* const* labels; /* one per element */
  size_t labels_len;
  const char* extra;
} RLMeshField;
/* A flat vector that holds several state fields. */
typedef struct RLMeshSplit {
  size_t struct_size;
  const RLMeshField* const* fields; /* up to a NULL */
  const char* extra;
} RLMeshSplit;
typedef struct RLMeshTextTag {
  size_t struct_size;
  const char* role;
  const char* extra;
} RLMeshTextTag;

/* What a model reads. A list in braces is in order of preference: .encoding = {A, B}. */
typedef struct RLMeshImage {
  size_t struct_size;
  const char* role;
  const char* part;
  uint32_t height; /* the env's */
  uint32_t width;
  RLMeshFitMode fit[4];             /* a list; needed when the aspect ratio changes */
  RLMeshImageLayout layout;         /* HWC */
  RLMeshDType dtype;                /* UINT8 */
  const double* normalize;          /* map 0..255 to low, high */
  RLMeshResample resample;          /* BILINEAR */
  uint32_t render[2];               /* the height and width to render at, for an env that can */
  RLMeshChannelOrder channel_order; /* RGB */
  uint32_t channels;
  uint32_t lead_dims;
  bool upside_down;
  bool allow_upscale;
  bool optional;
  const uint8_t* fill;      /* a missing optional image's value */
  uint32_t stack;           /* frames; 1 */
  RLMeshStackPad stack_pad; /* FIRST */
  const int32_t* offsets;   /* the steps to stack, 0 the newest */
  size_t offsets_len;
  double crop; /* keep this fraction of each side, or of the area */
  double crop_area;
  RLMeshCropMode crop_mode; /* ZOOM */
  uint32_t jpeg_quality;
  const char* extra;
} RLMeshImage;
typedef struct RLMeshStatePart {
  size_t struct_size;
  const char* role; /* NULL: a constant `fill` */
  uint32_t dim;
  RLMeshRotationEncoding encoding[8]; /* a list */
  RLMeshFrame frame;
  const double* range;
  const char* part;
  RLMeshPartSource source;        /* OBSERVATION; ACTION is the previous action */
  RLMeshProvenance provenance[4]; /* a list */
  RLMeshPolarity polarity;
  double unit; /* the SI size of one unit, before this part's own scale */
  bool optional;
  double fill;
  const uint32_t* index;
  const double* scale;
  const double* offset;
  const double* axis_scale; /* one per element */
  size_t axis_scale_len;
  const double* axis_offset;
  size_t axis_offset_len;
  const RLMeshRotation* post_rotate;
  const char* const* labels;
  size_t labels_len;
  const RLMeshCustomEncoding* custom_encoding; /* in place of encoding */
  const char* extra;
} RLMeshStatePart;
/* A vector of its components, in order. */
typedef struct RLMeshState {
  size_t struct_size;
  const RLMeshStatePart* const* components; /* up to a NULL */
  uint32_t pad_to;
  RLMeshDType dtype; /* FLOAT32 */
  const int64_t* reshape;
  size_t reshape_len;
  RLMeshStateContainer container; /* ARRAY */
  const double* clip;
  const char* extra;
} RLMeshState;
typedef struct RLMeshText {
  size_t struct_size;
  const char* role;
  RLMeshTextContainer container; /* STR */
  const char* fill;
  const char* extra;
} RLMeshText;
typedef struct RLMeshCustom {
  size_t struct_size;
  const char* transform; /* a registered "module:function" */
  const char* extra;
} RLMeshCustom;

/* One run of elements in an action. */
typedef struct RLMeshActuator {
  size_t struct_size;
  const char* role; /* NULL: elements the model does not set */
  uint32_t dim;
  RLMeshRotationEncoding encoding;
  RLMeshFrame frame;
  const double* range;
  const char* part;
  RLMeshReference reference;
  RLMeshPolarity polarity;
  double unit; /* the SI size of one unit, after this side's own scale */
  bool binary;
  bool invert;
  bool clip;
  bool optional;
  double fill;
  const double* threshold;
  const double* scale;
  const double* offset;
  const double* axis_scale; /* one per element */
  size_t axis_scale_len;
  const double* axis_offset;
  size_t axis_offset_len;
  const char* const* labels;
  size_t labels_len;
  const RLMeshCustomEncoding* custom_encoding; /* in place of encoding */
  const char* extra;
} RLMeshActuator;

/* A tree shaped as the observation is: a leaf, a dict or a tuple. */
typedef enum RLMeshNodeKind {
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
  RLMESH_NODE_CUSTOM = 10
} RLMeshNodeKind;
typedef struct RLMeshNode {
  RLMeshNodeKind kind;
  const void* value; /* the struct `kind` names; for DICT and TUPLE, entries up to a zeroed one */
} RLMeshNode;
typedef struct RLMeshNodeEntry {
  const char* key; /* NULL in a tuple */
  RLMeshNode node;
} RLMeshNodeEntry;

typedef struct RLMeshEnvTagsDesc {
  size_t struct_size;
  RLMeshNode observation;
  const RLMeshActuator* const* action; /* up to a NULL */
  const double* clip;                  /* the whole action's low, high */
} RLMeshEnvTagsDesc;
typedef struct RLMeshModelSpecDesc {
  size_t struct_size;
  RLMeshNode input;
  const RLMeshActuator* const* output; /* up to a NULL */
  RLMeshProjection allow[8];           /* a list */
  uint32_t execution;                  /* the actions of a chunk to play before the next predict */
  double tick_hz;                      /* the actions a second it was trained to give */
} RLMeshModelSpecDesc;
RLMESH_API RLMeshStatus rlmesh_env_tags_new(const RLMeshEnvTagsDesc* desc, RLMeshEnvTags** out);
RLMESH_API RLMeshStatus rlmesh_model_spec_new(const RLMeshModelSpecDesc* desc,
                                              RLMeshModelSpec** out);

#ifndef __cplusplus
#define RLMESH_NUMBER(value) (&(const double){value})
#define RLMESH_RANGE(low, high) ((const double[2]){(low), (high)})
#define RLMESH_LITERAL_(type, ...) (&(const type){.struct_size = sizeof(type), __VA_ARGS__})
#define RLMESH_LEAF_(kind, type, ...) {kind, RLMESH_LITERAL_(type, __VA_ARGS__)}
#define RLMESH_NODES_(kind, ...)            \
  {                                         \
    kind, (const RLMeshNodeEntry[]) {       \
      __VA_ARGS__, {                        \
        NULL, { RLMESH_NODE_INVALID, NULL } \
      }                                     \
    }                                       \
  }
#define RLMESH_POINTERS_(type, ...) ((const type* const[]){__VA_ARGS__, NULL})

#define RLMESH_DICT(...) RLMESH_NODES_(RLMESH_NODE_DICT, __VA_ARGS__)
#define RLMESH_TUPLE(...) RLMESH_NODES_(RLMESH_NODE_TUPLE, __VA_ARGS__)
#define RLMESH_IMAGE_TAG(...) RLMESH_LEAF_(RLMESH_NODE_IMAGE_TAG, RLMeshImageTag, __VA_ARGS__)
#define RLMESH_STATE_TAG(...) RLMESH_LEAF_(RLMESH_NODE_STATE_TAG, RLMeshStateTag, __VA_ARGS__)
#define RLMESH_SPLIT(...) RLMESH_LEAF_(RLMESH_NODE_SPLIT, RLMeshSplit, __VA_ARGS__)
#define RLMESH_TEXT_TAG(...) RLMESH_LEAF_(RLMESH_NODE_TEXT_TAG, RLMeshTextTag, __VA_ARGS__)
#define RLMESH_IMAGE(...) RLMESH_LEAF_(RLMESH_NODE_IMAGE, RLMeshImage, __VA_ARGS__)
#define RLMESH_STATE(...) RLMESH_LEAF_(RLMESH_NODE_STATE, RLMeshState, __VA_ARGS__)
#define RLMESH_TEXT(...) RLMESH_LEAF_(RLMESH_NODE_TEXT, RLMeshText, __VA_ARGS__)
#define RLMESH_CUSTOM(...) RLMESH_LEAF_(RLMESH_NODE_CUSTOM, RLMeshCustom, __VA_ARGS__)

#define RLMESH_FIELDS(...) RLMESH_POINTERS_(RLMeshField, __VA_ARGS__)
#define RLMESH_FIELD(...) RLMESH_LITERAL_(RLMeshField, __VA_ARGS__)
#define RLMESH_STATE_PARTS(...) RLMESH_POINTERS_(RLMeshStatePart, __VA_ARGS__)
#define RLMESH_STATE_PART(...) RLMESH_LITERAL_(RLMeshStatePart, __VA_ARGS__)
#define RLMESH_ACTUATORS(...) RLMESH_POINTERS_(RLMeshActuator, __VA_ARGS__)
#define RLMESH_ACTUATOR(...) RLMESH_LITERAL_(RLMeshActuator, __VA_ARGS__)
#endif

/* A custom observation transform. It writes an owned value, taken even on failure, and may be
 * called concurrently. user_data transfers only when the constructor succeeds. */
typedef RLMeshStatus (*RLMeshObsTransformFn)(void* user_data, const RLMeshValue* value,
                                             RLMeshValue** out);
RLMESH_API RLMeshStatus rlmesh_obs_transform_new(RLMeshObsTransformFn fn, void* user_data,
                                                 void (*free_user_data)(void* user_data),
                                                 RLMeshObsTransform** out);
RLMESH_API void rlmesh_obs_transform_free(RLMeshObsTransform* transform);
RLMESH_API RLMeshStatus rlmesh_advisory_repr(const RLMeshAdvisory* value, RLMeshBytes* out);
RLMESH_API void rlmesh_adapter_free(RLMeshAdapter* adapter);
RLMESH_API RLMeshStatus rlmesh_adapters_resolve(const RLMeshEnvTags* env_tags,
                                                const RLMeshSpaceSpec* observation_space,
                                                const RLMeshSpaceSpec* action_space,
                                                const RLMeshModelSpec* model_spec,
                                                const RLMeshResolveOptions* options,
                                                RLMeshAdapter** out);
RLMESH_API RLMeshStatus rlmesh_adapters_resolve_from_contract(const RLMeshEnvContract* contract,
                                                              const RLMeshModelSpec* model_spec,
                                                              const RLMeshResolveOptions* options,
                                                              RLMeshAdapter** out);
RLMESH_API RLMeshStatus rlmesh_adapter_transform_obs(RLMeshAdapter* adapter,
                                                     const RLMeshValue* raw_obs, RLMeshValue** out);
RLMESH_API RLMeshStatus rlmesh_adapter_transform_action(RLMeshAdapter* adapter,
                                                        const RLMeshValue* raw_action,
                                                        RLMeshValue** out);
RLMESH_API RLMeshStatus rlmesh_adapter_observe(RLMeshAdapter* adapter, const RLMeshValue* raw_obs);
RLMESH_API RLMeshStatus rlmesh_adapter_reset(RLMeshAdapter* adapter);
RLMESH_API RLMeshStatus rlmesh_adapter_explain(const RLMeshAdapter* adapter, RLMeshBytes* out);
RLMESH_API size_t rlmesh_adapter_advisories_len(const RLMeshAdapter* adapter);
RLMESH_API RLMeshStatus rlmesh_adapter_advisories_get(const RLMeshAdapter* adapter, size_t i,
                                                      RLMeshAdvisory* out);
RLMESH_API RLMeshStatus rlmesh_adapters_tag(RLMeshEnv* env, const RLMeshEnvTags* tags,
                                            const RLMeshTagOptions* options);
RLMESH_API RLMeshStatus rlmesh_adapters_tag_vector(RLMeshVectorEnv* env, const RLMeshEnvTags* tags,
                                                   const RLMeshTagOptions* options);
/* Remove only expected's registration (NULL = any). Existing routes keep theirs.
 * Writes false to out_removed before validation when it is non-NULL.
 * Empty/NULL names and NULL out_removed are invalid. Foreign deleters run after
 * releasing the registry lock. */
RLMESH_API RLMeshStatus rlmesh_ext_unregister_entrypoint(const char* entrypoint,
                                                         const RLMeshObsTransform* expected,
                                                         bool* out_removed);
RLMESH_API RLMeshStatus rlmesh_ext_register_entrypoint(const char* entrypoint,
                                                       const RLMeshObsTransform* transform);

/* Runtime of the translation unit including this header, not of the Rust
 * library behind the ABI. Used by the server options and rlmesh.hpp. */
#define RLMESH_DETAIL_STRINGIFY_IMPL(x) #x
#define RLMESH_DETAIL_STRINGIFY(x) RLMESH_DETAIL_STRINGIFY_IMPL(x)
#ifdef __cplusplus
#define RLMESH_DETAIL_HOST_LANGUAGE "c++"
/* C++ translation units may mix standards in one binary. Do not bake an
 * exact standard into shared inline wrapper definitions or advisory metadata. */
#else
#define RLMESH_DETAIL_HOST_LANGUAGE "c"
#if defined(__STDC_VERSION__) && __STDC_VERSION__ > 201710L
#define RLMESH_DETAIL_HOST_VERSION "23"
#define RLMESH_DETAIL_HOST_VERSION_CHARS '2', '3'
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201710L
#define RLMESH_DETAIL_HOST_VERSION "17"
#define RLMESH_DETAIL_HOST_VERSION_CHARS '1', '7'
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define RLMESH_DETAIL_HOST_VERSION "11"
#define RLMESH_DETAIL_HOST_VERSION_CHARS '1', '1'
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 199901L
#define RLMESH_DETAIL_HOST_VERSION "99"
#define RLMESH_DETAIL_HOST_VERSION_CHARS '9', '9'
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 199409L
#define RLMESH_DETAIL_HOST_VERSION "95"
#define RLMESH_DETAIL_HOST_VERSION_CHARS '9', '5'
#else
/* No standard macro: leave the language version undeclared. */
#endif
#endif

/* Clang defines GNU compatibility macros too, so check it first. */
#if defined(__clang_major__) && defined(__clang_minor__)
#define RLMESH_DETAIL_HOST_COMPILER                                            \
  ",\"toolchain\":{\"name\":\"clang\",\"version\":\"" RLMESH_DETAIL_STRINGIFY( \
      __clang_major__) "." RLMESH_DETAIL_STRINGIFY(__clang_minor__) "\"}"
#elif defined(__GNUC__) && defined(__GNUC_MINOR__)
#define RLMESH_DETAIL_HOST_COMPILER                                          \
  ",\"toolchain\":{\"name\":\"gcc\",\"version\":\"" RLMESH_DETAIL_STRINGIFY( \
      __GNUC__) "." RLMESH_DETAIL_STRINGIFY(__GNUC_MINOR__) "\"}"
#else
#define RLMESH_DETAIL_HOST_COMPILER ""
#endif

/* MSVC's packed _MSC_VER (e.g. 1944) becomes 19.44. An immutable
 * character array keeps this safe in C and C++98 without runtime initialization. */
#if defined(_MSC_VER) && !defined(__clang_major__) && !defined(__GNUC__)
static inline const char* rlmesh_detail_msvc_host_runtime(void) {
  /* clang-format off */
  static const char runtime[] = {
    '{', '"',
    'l', 'a', 'n', 'g', 'u', 'a', 'g', 'e', '"',
    ':', '"',
#ifdef __cplusplus
    'c', '+', '+',
#else
    'c',
#endif
    '"',
#ifdef RLMESH_DETAIL_HOST_VERSION
    ',', '"',
    'l', 'a', 'n', 'g', 'u', 'a', 'g', 'e', '_', 'v', 'e', 'r', 's', 'i', 'o', 'n', '"',
    ':', '"',
    RLMESH_DETAIL_HOST_VERSION_CHARS, '"',
#endif
    ',', '"',
    't', 'o', 'o', 'l', 'c', 'h', 'a', 'i', 'n', '"',
    ':', '{', '"',
    'n', 'a', 'm', 'e', '"',
    ':', '"',
    'm', 's', 'v', 'c', '"',
    ',', '"',
    'v', 'e', 'r', 's', 'i', 'o', 'n', '"',
    ':', '"',
    '0' + (_MSC_VER / 1000) % 10, '0' + (_MSC_VER / 100) % 10, '.', '0' + (_MSC_VER / 10) % 10, '0' + _MSC_VER % 10,
    '"',
    '}', '}', '\0'
  };
  /* clang-format on */
  return runtime;
}
#define RLMESH_HOST_RUNTIME_JSON rlmesh_detail_msvc_host_runtime()
#else
#ifdef RLMESH_DETAIL_HOST_VERSION
#define RLMESH_DETAIL_HOST_STANDARD ",\"language_version\":\"" RLMESH_DETAIL_HOST_VERSION "\""
#else
#define RLMESH_DETAIL_HOST_STANDARD ""
#endif
#define RLMESH_HOST_RUNTIME_JSON                 \
  "{\"language\":\"" RLMESH_DETAIL_HOST_LANGUAGE \
  "\"" RLMESH_DETAIL_HOST_STANDARD RLMESH_DETAIL_HOST_COMPILER "}"
#endif

/* ---- Env authoring and serving (facade) ---------------------------------- */

typedef struct RLMeshEnvServer RLMeshEnvServer;
/* Every sized input requires at least MIN_SIZE. NULL options means INIT;
 * unknown trailing bytes must be zero. {0} is refused. Explicit reserved
 * fields keep the layout free of implicit padding for later append-only fields. */

/* How a served env or model protects requests and answers. */
typedef enum RLMeshProtection {
  RLMESH_PROTECTION_INVALID = 0,
  RLMESH_PROTECTION_INTEGRITY = 1, /* "integrity": nobody can alter or forge one */
  RLMESH_PROTECTION_ENCRYPTED = 2  /* "encrypted": nobody on the network can read one either */
} RLMeshProtection;
/* The canonical spelling ("integrity"), static; NULL for INVALID or an unknown value. */
RLMESH_API const char* rlmesh_protection_str(RLMeshProtection protection);

/* protection unset: RLMESH_PAIR_PROTECTION, else integrity on a loopback address and
 * encrypted on any other. suites are the crypto suite names a client may connect with
 * ("classical"); NULL: RLMESH_PAIR_SUITES, else classical only; an empty list is refused.
 * post_quantum_integrity serves even when every allowed suite has a post-quantum key
 * exchange and payloads are integrity-only, which such an exchange does not protect. */
typedef struct RLMeshServeOptions {
  size_t struct_size;
  double close_timeout_seconds;
  const char* const* suites;
  size_t suites_len;
  RLMeshProtection protection;
  bool has_close_timeout_seconds;
  bool has_protection;
  bool post_quantum_integrity;
  uint8_t _reserved[1];
} RLMeshServeOptions;
#define RLMESH_SERVE_OPTIONS_INIT \
  {sizeof(RLMeshServeOptions), 0.0, NULL, 0, RLMESH_PROTECTION_INVALID, false, false, false, {0}}
#define RLMESH_SERVE_OPTIONS_MIN_SIZE sizeof(RLMeshServeOptions)

typedef struct RLMeshExtEnvServerOptions {
  size_t struct_size;
  const char* host_runtime_json;
  bool publish_describe;
  uint8_t _reserved[sizeof(size_t) - 1];
} RLMeshExtEnvServerOptions;
#define RLMESH_EXT_ENV_SERVER_OPTIONS_INIT \
  {sizeof(RLMeshExtEnvServerOptions), RLMESH_HOST_RUNTIME_JSON, false, {0}}
#define RLMESH_EXT_ENV_SERVER_OPTIONS_MIN_SIZE sizeof(RLMeshExtEnvServerOptions)

typedef struct RLMeshEnvServerOptions {
  size_t struct_size;
  /* Where to serve ("127.0.0.1:7447/env"); NULL is ":0/env", a free port. */
  const char* address;
  const RLMeshServeOptions* options;
  const RLMeshEnvTags* tags;
  const RLMeshExtEnvServerOptions* ext;
  bool close_env_on_shutdown;
  uint8_t _reserved[7];
} RLMeshEnvServerOptions;
#define RLMESH_ENV_SERVER_OPTIONS_INIT \
  {sizeof(RLMeshEnvServerOptions), NULL, NULL, NULL, NULL, true, {0}}
#define RLMESH_ENV_SERVER_OPTIONS_MIN_SIZE sizeof(RLMeshEnvServerOptions)

typedef struct RLMeshEnvAttributes {
  size_t struct_size;
  const RLMeshSpace* observation_space;
  const RLMeshSpace* action_space;
  const char* render_mode;
  const RLMeshValue* metadata;
  const char* id;
} RLMeshEnvAttributes;
#define RLMESH_ENV_ATTRIBUTES_INIT {sizeof(RLMeshEnvAttributes), NULL, NULL, NULL, NULL, NULL}
#define RLMESH_ENV_ATTRIBUTES_MIN_SIZE sizeof(RLMeshEnvAttributes)

typedef struct RLMeshVectorEnvAttributes {
  size_t struct_size;
  uint64_t num_envs;
  const RLMeshSpace* single_observation_space;
  const RLMeshSpace* single_action_space;
  const char* render_mode;
  const RLMeshValue* metadata;
  const char* id;
} RLMeshVectorEnvAttributes;
#define RLMESH_VECTOR_ENV_ATTRIBUTES_INIT \
  {sizeof(RLMeshVectorEnvAttributes), 0, NULL, NULL, NULL, NULL, NULL}
#define RLMESH_VECTOR_ENV_ATTRIBUTES_MIN_SIZE sizeof(RLMeshVectorEnvAttributes)

typedef struct RLMeshEnvVtable {
  size_t struct_size;
  RLMeshStatus (*reset)(void* user_data, const int64_t* seed, const RLMeshValue* options,
                        RLMeshValue** out_observation, RLMeshValue** out_info);
  RLMeshStatus (*step)(void* user_data, const RLMeshValue* action, RLMeshValue** out_observation,
                       double* out_reward, bool* out_terminated, bool* out_truncated,
                       RLMeshValue** out_info);
  /* Takes the env's next chunk of actions before the first is stepped (NULL = ignored).
   * Called once per chunk, counted from the reset, for an env whose metadata sets
   * RLMESH_ENV_CHUNK_KEY above 1; the last chunk is shorter when a step limit ends the
   * episode. The steps that follow play these actions unless the episode ends first. A
   * reset discards the plan. The env must also step without one. actions are borrowed. */
  RLMeshStatus (*plan)(void* user_data, const RLMeshValue* const* actions, size_t actions_len);
  RLMeshStatus (*render)(void* user_data, RLMeshValue** out_frame);
  RLMeshStatus (*close)(void* user_data);
  void (*free_user_data)(void* user_data);
} RLMeshEnvVtable;
#define RLMESH_ENV_VTABLE_INIT {sizeof(RLMeshEnvVtable), NULL, NULL, NULL, NULL, NULL, NULL}
#define RLMESH_ENV_VTABLE_MIN_SIZE sizeof(RLMeshEnvVtable)

typedef struct RLMeshVectorEnvVtable {
  size_t struct_size;
  RLMeshStatus (*reset)(void* user_data, const int64_t* seed, size_t seed_len,
                        const RLMeshValue* options, RLMeshValue** out_observation,
                        RLMeshValue** out_info);
  RLMeshStatus (*step)(void* user_data, const RLMeshValue* actions, RLMeshValue** out_observation,
                       double* out_rewards, bool* out_terminated, bool* out_truncated,
                       RLMeshValue** out_info);
  RLMeshStatus (*render)(void* user_data, RLMeshValue** out_frame);
  RLMeshStatus (*close)(void* user_data);
  void (*free_user_data)(void* user_data);
} RLMeshVectorEnvVtable;
#define RLMESH_VECTOR_ENV_VTABLE_INIT {sizeof(RLMeshVectorEnvVtable), NULL, NULL, NULL, NULL, NULL}
#define RLMESH_VECTOR_ENV_VTABLE_MIN_SIZE sizeof(RLMeshVectorEnvVtable)

/* Env handles copy vtables/attributes. State transfers only on success and
 * free_user_data runs once after the last library reference. Free never closes;
 * close runs at most once. One server, run or binding uses an env at a time, and
 * close on a busy env fails with RLMESH_ERR_RUNTIME. Callback outputs are taken
 * even on failure; NULL info means {}. Callbacks and state must be safe to move between threads. */
RLMESH_API RLMeshStatus rlmesh_env_new(const RLMeshEnvVtable* env_vtable, void* user_data,
                                       const RLMeshEnvAttributes* env_attributes, RLMeshEnv** out);
RLMESH_API RLMeshStatus rlmesh_vector_env_new(
    const RLMeshVectorEnvVtable* vector_env_vtable, void* user_data,
    const RLMeshVectorEnvAttributes* vector_env_attributes, RLMeshVectorEnv** out);
RLMESH_API RLMeshStatus rlmesh_env_close(RLMeshEnv* env);
RLMESH_API RLMeshStatus rlmesh_vector_env_close(RLMeshVectorEnv* vector_env);
RLMESH_API void rlmesh_env_free(RLMeshEnv* env);
RLMESH_API void rlmesh_vector_env_free(RLMeshVectorEnv* vector_env);

/* New binds. start runs callbacks on library threads; serve keeps lane 0 on
 * the caller. shutdown is allowed from a callback. Free shuts down and drains
 * all C callbacks, including any still running past the facade's timeout. */
RLMESH_API RLMeshStatus rlmesh_env_server_new(RLMeshEnv* const* envs, size_t envs_len,
                                              const RLMeshEnvServerOptions* options,
                                              RLMeshEnvServer** out);
RLMESH_API RLMeshStatus rlmesh_env_server_new_vector(RLMeshVectorEnv* vector_env,
                                                     const RLMeshEnvServerOptions* options,
                                                     RLMeshEnvServer** out);
RLMESH_API RLMeshStatus rlmesh_env_server_address(const RLMeshEnvServer* env_server,
                                                  RLMeshBytes* out);
RLMESH_API const RLMeshEnvContract* rlmesh_env_server_env_contract(
    const RLMeshEnvServer* env_server);
RLMESH_API RLMeshStatus rlmesh_env_server_start(RLMeshEnvServer* env_server);
RLMESH_API RLMeshStatus rlmesh_env_server_serve(RLMeshEnvServer* env_server);
/* timeout is seconds (NULL = no deadline). A stopped server sets out_stopped
 * true even when returning its background serve error, which is returned once.
 * Timeout expiry sets false; misuse and invalid inputs leave it untouched. */
RLMESH_API RLMeshStatus rlmesh_env_server_wait(RLMeshEnvServer* env_server, const double* timeout,
                                               bool* out_stopped);
RLMESH_API RLMeshStatus rlmesh_env_server_shutdown(RLMeshEnvServer* env_server);
RLMESH_API RLMeshStatus rlmesh_env_server_repr(const RLMeshEnvServer* env_server, RLMeshBytes* out);
RLMESH_API void rlmesh_env_server_free(RLMeshEnvServer* env_server);

/* EnvFactory callbacks run on the calling thread and are exclusive. Free never calls close.
 * Each make callback output is owned, even on failure; exactly one env kind
 * must be returned on success. Returned handles remain the caller's to free. */
typedef struct RLMeshEnvFactory RLMeshEnvFactory;
typedef struct RLMeshVariantSink RLMeshVariantSink;
typedef struct RLMeshExtCancelToken RLMeshExtCancelToken;
RLMESH_API RLMeshStatus rlmesh_ext_cancel_token_new(RLMeshExtCancelToken** out);
RLMESH_API RLMeshStatus rlmesh_ext_cancel_token_clone(const RLMeshExtCancelToken* ext_cancel_token,
                                                      RLMeshExtCancelToken** out);
RLMESH_API RLMeshStatus rlmesh_ext_cancel_token_cancel(RLMeshExtCancelToken* ext_cancel_token);
RLMESH_API void rlmesh_ext_cancel_token_free(RLMeshExtCancelToken* ext_cancel_token);

typedef struct RLMeshExtEnvFactoryServeOptions {
  size_t struct_size;
  const char* host_runtime_json;
} RLMeshExtEnvFactoryServeOptions;
/* Supplies the caller's host runtime; on MSVC valid only for automatic storage. */
#define RLMESH_EXT_ENV_FACTORY_SERVE_OPTIONS_INIT \
  {sizeof(RLMeshExtEnvFactoryServeOptions), RLMESH_HOST_RUNTIME_JSON}
#define RLMESH_EXT_ENV_FACTORY_SERVE_OPTIONS_MIN_SIZE sizeof(RLMeshExtEnvFactoryServeOptions)

typedef struct RLMeshEnvFactoryServeOptions {
  size_t struct_size;
  int64_t num_envs;               /* 1; <= 1 serves one env */
  const RLMeshValue* make_kwargs; /* DICT; NULL = {} */
  RLMeshExtCancelToken* cancel;   /* NULL = none, borrowed for the call */
  uint64_t _reserved;             /* 0 */
  const RLMeshExtEnvFactoryServeOptions* ext;
#if UINTPTR_MAX == UINT32_MAX
  uint8_t _reserved1[4]; /* Explicit tail for 32-bit ABIs with 8-byte uint64 alignment. */
#endif
} RLMeshEnvFactoryServeOptions;
#if UINTPTR_MAX == UINT32_MAX
#define RLMESH_ENV_FACTORY_SERVE_OPTIONS_INIT \
  {sizeof(RLMeshEnvFactoryServeOptions), 1, NULL, NULL, 0, NULL, {0}}
#else
#define RLMESH_ENV_FACTORY_SERVE_OPTIONS_INIT \
  {sizeof(RLMeshEnvFactoryServeOptions), 1, NULL, NULL, 0, NULL}
#endif

typedef struct RLMeshTagParam {
  size_t struct_size;
  const char* name;            /* required */
  const RLMeshValue* default_; /* required; one of choices */
  const RLMeshValue* choices;  /* LIST, non-empty */
} RLMeshTagParam;
#define RLMESH_TAG_PARAM_INIT {sizeof(RLMeshTagParam), NULL, NULL, NULL}

typedef struct RLMeshEnvFactoryAttributes { /* deep-copied at rlmesh_env_factory_new */
  size_t struct_size;
  const RLMeshEnvTags* tags; /* NULL = None */
  const RLMeshTagParam* const* tag_params;
  size_t tag_params_len; /* () */
  const char* const* reset_options;
  size_t reset_options_len;     /* () */
  const char* workflow_edition; /* NULL = None */
} RLMeshEnvFactoryAttributes;
#define RLMESH_ENV_FACTORY_ATTRIBUTES_INIT \
  {sizeof(RLMeshEnvFactoryAttributes), NULL, NULL, 0, NULL, 0, NULL}

typedef struct RLMeshEnvFactoryVtable {
  size_t struct_size;
  RLMeshStatus (*prepare)(void* user_data); /* NULL = no-op */
  RLMeshStatus (*make)(void* user_data, const RLMeshValue* kwargs /* DICT, discriminants bound */,
                       RLMeshEnv** out_env,
                       RLMeshVectorEnv** out_vector_env); /* required; exactly one set */
  RLMeshStatus (*tags_for)(void* user_data, const RLMeshValue* params,
                           RLMeshEnvTags** out); /* NULL = tags */
  RLMeshStatus (*enumerate_variants)(void* user_data,
                                     RLMeshVariantSink* sink); /* NULL = not defined */
  RLMeshStatus (*close)(void* user_data);                      /* NULL = no-op */
  void (*free_user_data)(void* user_data);                     /* NULL = none */
} RLMeshEnvFactoryVtable;
#define RLMESH_ENV_FACTORY_VTABLE_INIT \
  {sizeof(RLMeshEnvFactoryVtable), NULL, NULL, NULL, NULL, NULL, NULL}

/* Factory. new runs the branch-table check; attributes NULL = INIT. */
RLMESH_API RLMeshStatus rlmesh_env_factory_new(const RLMeshEnvFactoryVtable* vtable,
                                               void* user_data,
                                               const RLMeshEnvFactoryAttributes* attributes,
                                               RLMeshEnvFactory** out);
RLMESH_API void rlmesh_env_factory_free(
    RLMeshEnvFactory* factory); /* never calls close; NULL no-op */
/* Stamps tags, branch parameters and reset-option keys on the made env. On RLMESH_OK
 * exactly one of *out_env / *out_vector_env is non-NULL (the caller's) and the other is
 * set to NULL; on any other status neither is written. */
RLMESH_API RLMeshStatus rlmesh_env_factory_make(RLMeshEnvFactory* factory,
                                                const RLMeshValue* kwargs /* DICT; NULL = {} */,
                                                RLMeshEnv** out_env,
                                                RLMeshVectorEnv** out_vector_env);
RLMESH_API RLMeshStatus
rlmesh_env_factory_serve(RLMeshEnvFactory* factory, const char* address,
                         const RLMeshEnvFactoryServeOptions* options /* NULL = INIT */);
/* Runs preparation, make/stamping, binding and describe publication on this
 * thread, then starts all lanes on library threads without signal handlers.
 * On success the caller owns *out and may immediately reuse/free the factory.
 * The server closes made envs on shutdown; free it to release them. It watches
 * a clone of cancel until serving stops; wait or shutdown reports cancellation
 * once, whichever observes it first. A binding borrow or another hook in
 * progress refuses with RLMESH_ERR_RUNTIME. On failure *out is NULL and made
 * envs are closed and freed. The factory itself is never closed. */
RLMESH_API RLMeshStatus rlmesh_ext_env_factory_start(
    RLMeshEnvFactory* factory, const char* address,
    const RLMeshEnvFactoryServeOptions* options /* NULL = INIT */, RLMeshEnvServer** out);

/* Adds one variant to the sink enumerate_variants is lent. id is required; params and metadata are
 * dicts, copied, NULL for none. */
RLMESH_API RLMeshStatus rlmesh_variant_sink_push(RLMeshVariantSink* sink, const char* id,
                                                 const RLMeshValue* params,
                                                 const RLMeshValue* metadata);

#define RLMESH_ENV_FACTORY_SERVE_OPTIONS_MIN_SIZE offsetof(RLMeshEnvFactoryServeOptions, _reserved)

#define RLMESH_TAG_PARAM_MIN_SIZE sizeof(RLMeshTagParam)

#define RLMESH_ENV_FACTORY_ATTRIBUTES_MIN_SIZE sizeof(RLMeshEnvFactoryAttributes)

#define RLMESH_ENV_FACTORY_VTABLE_MIN_SIZE sizeof(RLMeshEnvFactoryVtable)

/* ---- Policy / Model (facade) --------------------------------------------- */

typedef struct RLMeshModel RLMeshModel;
typedef enum RLMeshSpecKind {
  RLMESH_SPEC_KIND_INVALID = 0,
  RLMESH_SPEC_KIND_NONE = 1,
  RLMESH_SPEC_KIND_MODEL_SPEC = 2,
  RLMESH_SPEC_KIND_NO_ADAPTER = 3
} RLMeshSpecKind;
typedef struct RLMeshSpecArg { /* by value, frozen per ABI generation */
  RLMeshSpecKind kind;
  const RLMeshModelSpec* spec; /* MODEL_SPEC only; deep-copied by the consumer */
} RLMeshSpecArg;

#define RLMESH_CORNER_PREDICT 1u
#define RLMESH_CORNER_PREDICT_CHUNK 2u
#define RLMESH_CORNER_PREDICT_BATCH 4u
#define RLMESH_CORNER_PREDICT_CHUNK_BATCH 8u

typedef struct RLMeshEpisodeState RLMeshEpisodeState; /* borrowed, valid for the call */
/* true and *out = value when present (a stored NULL is a value); false when missing. */
RLMESH_API bool rlmesh_episode_state_get(const RLMeshEpisodeState* episode_state, const char* key,
                                         void** out);
/* On RLMESH_OK value (and free_value, NULL = none) pass to the state, and replacing a
 * key frees the old value first; on nonzero free_value is not called, the caller still
 * owns value, and the state is unchanged. Re-setting the same pointer keeps the value
 * alive and updates its free function without calling the previous one. */
RLMESH_API RLMeshStatus rlmesh_episode_state_set(RLMeshEpisodeState* episode_state, const char* key,
                                                 void* value, void (*free_value)(void* value));
RLMESH_API bool rlmesh_episode_state_remove(RLMeshEpisodeState* episode_state, const char* key);
RLMESH_API size_t rlmesh_episode_state_len(const RLMeshEpisodeState* episode_state);

/* One row's episode identity. `episode_id` is runtime-minted and never repeats,
 * so a stateful model keys per-episode state by it.
 *
 * `predict_index` is 0 on the first predict under the episode, then +1 per
 * predict until on_episode_end drops it. `predict_seed` mixes the episode's reset
 * seed with that ordinal (rlmesh_predict_seed) so a stochastic policy can seed
 * each forward reproducibly; has_predict_seed is false when the episode was reset
 * without a seed. A model holds at most 65536 live episodes and never evicts one:
 * a predict that would start one more fails with RLMESH_ERR_RUNTIME before the
 * callback runs. */
typedef struct RLMeshPredictContext { /* struct_size = the library's sizeof */
  size_t struct_size;
  const char* episode_id;
  bool has_episode_seed;
  uint8_t _reserved0[7];
  int64_t episode_seed;
  uint64_t predict_index;
  bool has_predict_seed;
  uint8_t _reserved1[7];
  int64_t predict_seed;
  RLMeshEpisodeState* state;
  /* The spaces of the env the episode runs in, NULL when no env is known. Borrowed for the
   * call; clone one to keep it. A model with no adapter answers in action_space. */
  const RLMeshSpaceSpec* observation_space;
  const RLMeshSpaceSpec* action_space;
} RLMeshPredictContext;
/* Lent: a reader treats any field struct_size does not cover as this value. */
#define RLMESH_PREDICT_CONTEXT_INIT \
  {sizeof(RLMeshPredictContext), "", false, {0}, 0, 0, false, {0}, 0, NULL, NULL, NULL}

typedef struct RLMeshLoadKey { /* by value, frozen per ABI generation */
  const char* name;            /* nonempty, unique */
  bool required;
  uint8_t _reserved[sizeof(size_t) - 1]; /* no default in load */
} RLMeshLoadKey;

/* Corners write OWNED values into pre-zeroed out slots. On nonzero the library
 * frees rows already written. context(s) is NULL for a slot context_corners leaves out. */
typedef struct RLMeshModelVtable {
  size_t struct_size;
  RLMeshStatus (*predict)(void* user_data, const RLMeshValue* observation,
                          const RLMeshPredictContext* context, RLMeshValue** out_action);
  RLMeshStatus (*predict_chunk)(void* user_data, const RLMeshValue* observation,
                                uint32_t execution_horizon, const RLMeshPredictContext* context,
                                RLMeshValue** out_chunk);
  RLMeshStatus (*predict_batch)(void* user_data, const RLMeshValue* const* observations,
                                size_t count, const RLMeshPredictContext* const* contexts,
                                RLMeshValue** out_actions);
  RLMeshStatus (*predict_chunk_batch)(void* user_data, const RLMeshValue* const* observations,
                                      size_t count, uint32_t execution_horizon,
                                      const RLMeshPredictContext* const* contexts,
                                      RLMeshValue** out_chunks);
  /* The CPU half of a predict (NULL = none), run on another thread while the predict before
   * it runs: it may share user_data with a running predict slot, and must not read or change
   * per-episode state. predict and predict_chunk then receive what preprocess wrote, and the
   * batch slots what preprocess_batch wrote. It must not close or free its model. preprocess_batch
   * NULL calls preprocess per row. A failure fails the predict. */
  RLMeshStatus (*preprocess)(void* user_data, const RLMeshValue* observation, RLMeshValue** out);
  RLMeshStatus (*preprocess_batch)(void* user_data, const RLMeshValue* const* observations,
                                   size_t count, RLMeshValue** out);
  RLMeshStatus (*on_episode_end)(void* user_data, const char* episode_id);
  RLMeshStatus (*close)(void* user_data);
  RLMeshStatus (*load)(void* user_data, const RLMeshValue* kwargs);
  RLMeshStatus (*loaded_native_chunk)(void* user_data, bool* out_has, uint32_t* out);
  void (*free_user_data)(void* user_data);
  uint32_t context_corners; /* 0: every slot; else bits of non-NULL slots, or RLMESH_ERR_TYPE */
  uint32_t _reserved0;
  RLMeshSpecArg spec; /* {RLMESH_SPEC_KIND_NONE, NULL} */
  bool allow_fusion;  /* true */
  bool has_native_chunk;
  uint8_t _reserved1[2]; /* false */
  uint32_t native_chunk; /* static K for describe; 0 with has_native_chunk: ValueError class */
  const char* workflow_edition;   /* NULL = None */
  const RLMeshLoadKey* load_keys; /* NULL = None: every key reaches load */
  size_t
      load_keys_len; /* entries, deep-copied; non-NULL with 0 = []; NULL with >0: RLMESH_ERR_TYPE */
  /* Options to add to the env reset that starts an episode: episode is a dict
   * of episode_id, seed and trial_index; leave a dict in *out_options, or
   * NULL to add none. NULL slot = adds none. */
  RLMeshStatus (*reset_options)(void* user_data, const RLMeshValue* episode,
                                RLMeshValue** out_options);
  /* The execution horizon load() chose for its checkpoint, read once after
   * load (as loaded_native_chunk): a run naming none executes at it, above the
   * spec's timing. NULL slot or *out_has false = none. */
  RLMeshStatus (*loaded_execution_horizon)(void* user_data, bool* out_has, uint32_t* out);
} RLMeshModelVtable;
#define RLMESH_MODEL_VTABLE_INIT  \
  {sizeof(RLMeshModelVtable),     \
   NULL,                          \
   NULL,                          \
   NULL,                          \
   NULL,                          \
   NULL,                          \
   NULL,                          \
   NULL,                          \
   NULL,                          \
   NULL,                          \
   NULL,                          \
   NULL,                          \
   0,                             \
   0,                             \
   {RLMESH_SPEC_KIND_NONE, NULL}, \
   true,                          \
   false,                         \
   {0},                           \
   0,                             \
   NULL,                          \
   NULL,                          \
   0,                             \
   NULL,                          \
   NULL}

typedef struct RLMeshModelOptions {
  size_t struct_size;
  RLMeshSpecArg spec; /* NONE = vtable's */
  RLMeshStatus (*on_episode_end)(void* hook_user_data,
                                 const char* episode_id); /* NULL = vtable's */
  RLMeshStatus (*on_close)(void* hook_user_data);         /* NULL = vtable's close */
  void* hook_user_data;
  void (*free_hook_user_data)(void* hook_user_data);
  bool trust_entrypoints;
  uint8_t _reserved[sizeof(size_t) - 1]; /* false */
} RLMeshModelOptions;
#define RLMESH_MODEL_OPTIONS_INIT \
  {sizeof(RLMeshModelOptions), {RLMESH_SPEC_KIND_NONE, NULL}, NULL, NULL, NULL, NULL, false, {0}}

typedef struct RLMeshExtModelServeOptions {
  size_t struct_size;
  bool no_signal_handlers; /* false installs handlers */
  uint8_t _reserved[sizeof(size_t) - 1];
} RLMeshExtModelServeOptions;
#define RLMESH_EXT_MODEL_SERVE_OPTIONS_INIT {sizeof(RLMeshExtModelServeOptions), false, {0}}

typedef struct RLMeshModelServeOptions {
  size_t struct_size;
  const RLMeshServeOptions* options;     /* NULL = None (Env) */
  RLMeshExtCancelToken* cancel;          /* NULL = none, borrowed */
  const RLMeshExtModelServeOptions* ext; /* NULL = none */
  /* The name the model is reached by at address; NULL reads it off address. */
  const char* name;
} RLMeshModelServeOptions;
#define RLMESH_MODEL_SERVE_OPTIONS_INIT {sizeof(RLMeshModelServeOptions), NULL, NULL, NULL, NULL}

/* Serves the model until it is cancelled. address names the model (":0/policy",
 * "127.0.0.1:7448/policy"), or leaves the name to options->name. A model from
 * rlmesh_model_from_address is served elsewhere and is refused. */
RLMESH_API RLMeshStatus
rlmesh_model_serve(RLMeshModel* model, const char* address,
                   const RLMeshModelServeOptions* options /* NULL = INIT */);

RLMESH_API RLMeshStatus rlmesh_model_new(const RLMeshModelVtable* vtable, void* user_data,
                                         const RLMeshModelOptions* options, RLMeshModel** out);
RLMESH_API RLMeshStatus rlmesh_model_from_config(const RLMeshModelVtable* model_vtable,
                                                 void* user_data, const RLMeshValue* config,
                                                 RLMeshModel** out);
/* How a model served elsewhere is dialled; suites and post_quantum_integrity are as in
 * RLMeshServeOptions, for the connection to it. */
typedef struct RLMeshRemoteModelOptions {
  size_t struct_size;
  const char* const* suites;
  size_t suites_len;
  bool post_quantum_integrity;
  uint8_t _reserved[sizeof(size_t) - 1];
} RLMeshRemoteModelOptions;
#define RLMESH_REMOTE_MODEL_OPTIONS_MIN_SIZE sizeof(RLMeshRemoteModelOptions)
#define RLMESH_REMOTE_MODEL_OPTIONS_INIT {sizeof(RLMeshRemoteModelOptions), NULL, 0, false, {0}}
/* A model served elsewhere, reached by its address ("lab:7448/openpi"). It runs and
 * binds like a local model, and nothing dials until then. An address that names no model
 * is RLMESH_ERR_INVALID_ARGUMENT. Serve and describe refuse it (RLMESH_ERR_TYPE). */
RLMESH_API RLMeshStatus rlmesh_model_from_address(
    const char* address, const RLMeshRemoteModelOptions* options /* NULL = INIT */,
    RLMeshModel** out);
RLMESH_API RLMeshStatus rlmesh_model_close(RLMeshModel* model);
RLMESH_API void rlmesh_model_free(RLMeshModel* model);
/* The seed a model predicts under: its episode's reset seed mixed with predict_index. */
RLMESH_API int64_t rlmesh_predict_seed(int64_t episode_seed, uint64_t predict_index);

#define RLMESH_MODEL_VTABLE_MIN_SIZE offsetof(RLMeshModelVtable, reset_options)

#define RLMESH_MODEL_OPTIONS_MIN_SIZE sizeof(RLMeshModelOptions)

#define RLMESH_PREDICT_CONTEXT_MIN_SIZE sizeof(RLMeshPredictContext)

#define RLMESH_MODEL_SERVE_OPTIONS_MIN_SIZE offsetof(RLMeshModelServeOptions, name)

#define RLMESH_EXT_MODEL_SERVE_OPTIONS_MIN_SIZE sizeof(RLMeshExtModelServeOptions)

/* ---- Describe (facade) -------------------------------------------------- */

typedef enum RLMeshDescribeKind {
  RLMESH_DESCRIBE_KIND_INVALID = 0,
  RLMESH_DESCRIBE_KIND_ENV = 1,
  RLMESH_DESCRIBE_KIND_MODEL = 2
} RLMeshDescribeKind;
typedef struct RLMeshDescribeJsonOptions {
  size_t struct_size;
  const char* generated_at;
  const RLMeshEnv* const* served_env;
  size_t served_env_len;
  const RLMeshVectorEnv* served_vector_env;
  RLMeshDescribeKind kind;
  bool has_kind;
  uint8_t _reserved[3];
} RLMeshDescribeJsonOptions;
#define RLMESH_DESCRIBE_JSON_OPTIONS_MIN_SIZE sizeof(RLMeshDescribeJsonOptions)
#define RLMESH_DESCRIBE_JSON_OPTIONS_INIT                       \
  {sizeof(RLMeshDescribeJsonOptions), NULL,  NULL,     0, NULL, \
   RLMESH_DESCRIBE_KIND_INVALID,      false, {0, 0, 0}}
/* The describe envelope as JSON; NULL options means INIT. The vtable form calls no vtable slot,
 * and the factory form builds a representative env.
 * served_env NULL/0 = None; non-NULL/0 is an invalid empty list. At most one
 * served form may be set. It replaces the default build and is never closed.
 * The edition is the type's declaration, else the oldest one the build knows. */
RLMESH_API RLMeshStatus rlmesh_model_vtable_describe_json(const RLMeshModelVtable* vtable,
                                                          const RLMeshDescribeJsonOptions* options,
                                                          RLMeshBytes* out);
RLMESH_API RLMeshStatus rlmesh_model_describe_json(const RLMeshModel* model,
                                                   const RLMeshDescribeJsonOptions* options,
                                                   RLMeshBytes* out);
RLMESH_API RLMeshStatus rlmesh_env_factory_describe_json(RLMeshEnvFactory* env_factory,
                                                         const RLMeshDescribeJsonOptions* options,
                                                         RLMeshBytes* out);
/* Served-env describe shorthand: reads the server's resolved snapshot, including its host
 * declaration, before/after start and shutdown. */
RLMESH_API RLMeshStatus rlmesh_ext_env_server_describe_json(const RLMeshEnvServer* env_server,
                                                            RLMeshBytes* out);

/* ---- A run's clock ------------------------------------------------------- */

typedef enum RLMeshClockKind {
  RLMESH_CLOCK_KIND_INVALID = 0,
  RLMESH_CLOCK_KIND_STEPPED = 1, /* "stepped": the world waits for the model */
  RLMESH_CLOCK_KIND_WALL = 2     /* "wall": the world does not wait; a run refuses it */
} RLMeshClockKind;
/* The canonical spelling ("stepped"), static; NULL for INVALID or an unknown value. */
RLMESH_API const char* rlmesh_clock_kind_str(RLMeshClockKind kind);

typedef enum RLMeshClockSpanKind {
  RLMESH_CLOCK_SPAN_KIND_INVALID = 0,
  RLMESH_CLOCK_SPAN_KIND_NONE = 1, /* not given */
  RLMESH_CLOCK_SPAN_KIND_TICKS = 2,
  RLMESH_CLOCK_SPAN_KIND_SECONDS = 3
} RLMeshClockSpanKind;
/* A stretch of a run's time, by value, frozen per ABI generation. Ticks always work.
 * Seconds become ticks at the env's step rate, which the env declares under
 * RLMESH_ENV_TICK_HZ_KEY or the clock gives in tick_hz. */
typedef struct RLMeshClockSpan {
  RLMeshClockSpanKind kind;
  uint32_t ticks;
  double seconds;
} RLMeshClockSpan;
static inline RLMeshClockSpan rlmesh_clock_span_ticks(uint32_t ticks) {
  RLMeshClockSpan span;
  span.kind = RLMESH_CLOCK_SPAN_KIND_TICKS;
  span.ticks = ticks;
  span.seconds = 0.0;
  return span;
}
static inline RLMeshClockSpan rlmesh_clock_span_seconds(double seconds) {
  RLMeshClockSpan span;
  span.kind = RLMESH_CLOCK_SPAN_KIND_SECONDS;
  span.ticks = 0;
  span.seconds = seconds;
  return span;
}

/* A run's timing. INIT is the stepped clock with nothing set: the model's own cadence and
 * no latency.
 *
 * replan_every is how much of each predicted chunk plays before the model is asked again.
 * latency charges each chunk after an episode's first: it is computed from the observation
 * that long before it takes effect, while the chunk before it plays, and starts with the
 * action meant for the tick it starts on. A chunk declared shorter than latency and
 * replan_every together is refused, and one of undeclared length replans early; a model that
 * returns one action at a time plays that action late. It is
 * at most replan_every, and below it for a model that reads observation history. tick_hz is
 * the env's step rate, for an env that declares none; one that contradicts the env's is
 * refused. */
typedef struct RLMeshClock {
  size_t struct_size;
  RLMeshClockSpan replan_every;
  RLMeshClockSpan latency;
  double tick_hz;
  RLMeshClockKind kind;
  bool has_tick_hz;
  uint8_t _reserved[3];
} RLMeshClock;
#define RLMESH_CLOCK_MIN_SIZE sizeof(RLMeshClock)
#define RLMESH_CLOCK_INIT                 \
  {sizeof(RLMeshClock),                   \
   {RLMESH_CLOCK_SPAN_KIND_NONE, 0, 0.0}, \
   {RLMESH_CLOCK_SPAN_KIND_NONE, 0, 0.0}, \
   0.0,                                   \
   RLMESH_CLOCK_KIND_STEPPED,             \
   false,                                 \
   {0, 0, 0}}
RLMESH_API RLMeshStatus rlmesh_clock_repr(const RLMeshClock* clock, RLMeshBytes* out);

typedef enum RLMeshTransportKind {
  RLMESH_TRANSPORT_KIND_INVALID = 0,
  RLMESH_TRANSPORT_KIND_PLAYS = 1,    /* "plays": chunks of ticks could go in one request */
  RLMESH_TRANSPORT_KIND_PER_TICK = 2, /* "per_tick": one request per tick, see reason */
  RLMESH_TRANSPORT_KIND_MIXED = 3     /* "mixed": merged runs went different ways */
} RLMeshTransportKind;
/* The canonical spelling ("per_tick"), static; NULL for INVALID or an unknown value. */
RLMESH_API const char* rlmesh_transport_kind_str(RLMeshTransportKind kind);

/* Why a run sent its env one request per tick. */
typedef enum RLMeshPerTickReason {
  RLMESH_PER_TICK_REASON_INVALID = 0,
  RLMESH_PER_TICK_REASON_SWITCH = 1,             /* RLMESH_ENV_PLAY=0 */
  RLMESH_PER_TICK_REASON_ENV_CANNOT_PLAY = 2,    /* the env's server does not play chunks */
  RLMESH_PER_TICK_REASON_REPLANS_EVERY_TICK = 3, /* there is nothing to send ahead */
  RLMESH_PER_TICK_REASON_UNDECLARED = 4,         /* an observer has not said what it does */
  RLMESH_PER_TICK_REASON_REACHES_ENV = 5,        /* a hook or viewer can reach the env in process */
  RLMESH_PER_TICK_REASON_TRANSFORMS_ACTIONS = 6, /* a hook transforms actions per tick */
  RLMESH_PER_TICK_REASON_TIME_CAP = 7,           /* max_episode_seconds is set */
  RLMESH_PER_TICK_REASON_UNSEEDED = 8            /* a hook may end an episode of an unseeded run */
} RLMeshPerTickReason;
/* The canonical spelling ("time_cap"), static; NULL for INVALID or an unknown value. */
RLMESH_API const char* rlmesh_per_tick_reason_str(RLMeshPerTickReason reason);

/* How a run's env took its ticks. A reason is set exactly for PER_TICK. */
typedef struct RLMeshEnvTransport {
  size_t struct_size;
  uint64_t plays;         /* requests that carried a chunk of ticks */
  uint64_t played_ticks;  /* the ticks they carried that the run applied */
  uint64_t stepped_ticks; /* the ticks sent one request each */
  RLMeshTransportKind kind;
  RLMeshPerTickReason reason;
  bool has_reason;
  uint8_t _reserved[7];
} RLMeshEnvTransport;
#define RLMESH_ENV_TRANSPORT_MIN_SIZE sizeof(RLMeshEnvTransport)
#define RLMESH_ENV_TRANSPORT_INIT                                               \
  {sizeof(RLMeshEnvTransport),     0,     0,  0, RLMESH_TRANSPORT_KIND_INVALID, \
   RLMESH_PER_TICK_REASON_INVALID, false, {0}}
/* One line for people. */
RLMESH_API RLMeshStatus rlmesh_env_transport_str(const RLMeshEnvTransport* env_transport,
                                                 RLMeshBytes* out);

/* The clock a run followed, resolved against its env and model. */
typedef struct RLMeshClockSummary {
  size_t struct_size;
  double tick_hz; /* with has_tick_hz: the env declares a rate or the clock gives one */
  /* Why the run followed other settings than the clock asked for, NULL otherwise. */
  const char* note;
  /* NULL when the run never reached its first reset. */
  const RLMeshEnvTransport* transport;
  RLMeshClockKind kind;
  uint32_t replan_every; /* ticks between replans */
  uint32_t model_chunk;  /* with has_model_chunk: the model's declared chunk length */
  uint32_t env_chunk;    /* the env's chunk, in ticks */
  uint32_t latency;      /* ticks each chunk after an episode's first was charged */
  bool has_tick_hz;
  bool tick_hz_given; /* the clock gave the rate, for an env that declares none */
  bool has_model_chunk;
  uint8_t _reserved[1];
} RLMeshClockSummary;
#define RLMESH_CLOCK_SUMMARY_MIN_SIZE sizeof(RLMeshClockSummary)
#define RLMESH_CLOCK_SUMMARY_INIT \
  {sizeof(RLMeshClockSummary),    \
   0.0,                           \
   NULL,                          \
   NULL,                          \
   RLMESH_CLOCK_KIND_INVALID,     \
   0,                             \
   0,                             \
   0,                             \
   0,                             \
   false,                         \
   false,                         \
   false,                         \
   {0}}
/* The summary for people, a line each for the clock, replan cadence, latency, env and
 * lateness. */
RLMESH_API RLMeshStatus rlmesh_clock_summary_str(const RLMeshClockSummary* clock_summary,
                                                 RLMeshBytes* out);

/* ---- Running: facade targets, observers and results ---------------------- */

typedef struct RLMeshRunResult RLMeshRunResult;
typedef struct RLMeshRunHooks RLMeshRunHooks;
typedef struct RLMeshRunContext RLMeshRunContext;
typedef enum RLMeshModelTargetKind {
  RLMESH_MODEL_TARGET_KIND_INVALID = 0,
  RLMESH_MODEL_TARGET_KIND_MODEL = 1,
  RLMESH_MODEL_TARGET_KIND_RANDOM_SAMPLE = 3
} RLMeshModelTargetKind;
typedef enum RLMeshEnvTargetKind {
  RLMESH_ENV_TARGET_KIND_INVALID = 0,
  RLMESH_ENV_TARGET_KIND_ADDRESS = 1,
  RLMESH_ENV_TARGET_KIND_ENV_SERVER = 2,
  RLMESH_ENV_TARGET_KIND_ENV = 5,
  RLMESH_ENV_TARGET_KIND_VECTOR_ENV = 6,
  RLMESH_ENV_TARGET_KIND_ENV_FACTORY = 7
} RLMeshEnvTargetKind;
/* Frozen by-value layouts. Constructors borrow handles and addresses. An open remote env
 * holds its env, so to run or bind that env, close the client and give its address. */
typedef struct RLMeshModelTarget {
  RLMeshModelTargetKind kind;
  const void* handle;
} RLMeshModelTarget;
typedef struct RLMeshEnvTarget {
  RLMeshEnvTargetKind kind;
  const void* handle;
  const char* address;
} RLMeshEnvTarget;
#ifdef __cplusplus
#define RLMESH_RANDOM_SAMPLE (RLMeshModelTarget{RLMESH_MODEL_TARGET_KIND_RANDOM_SAMPLE, NULL})
#else
#define RLMESH_RANDOM_SAMPLE ((RLMeshModelTarget){RLMESH_MODEL_TARGET_KIND_RANDOM_SAMPLE, NULL})
#endif
RLMESH_API RLMeshModelTarget rlmesh_model_target(RLMeshModel* model);
RLMESH_API RLMeshEnvTarget rlmesh_address_target(const char* value);
RLMESH_API RLMeshEnvTarget rlmesh_env_server_target(const RLMeshEnvServer* env_server);
RLMESH_API RLMeshEnvTarget rlmesh_env_target(const RLMeshEnv* env);
RLMESH_API RLMeshEnvTarget rlmesh_vector_env_target(const RLMeshVectorEnv* vector_env);
RLMESH_API RLMeshEnvTarget rlmesh_env_factory_target(const RLMeshEnvFactory* env_factory);

typedef struct RLMeshEpisodeResult {
  size_t struct_size;
  int64_t index;
  bool has_seed;
  int64_t seed;
  int64_t steps;
  double reward;
  bool terminated;
  bool truncated;
  bool has_success;
  bool success;
  double duration_s;
  bool has_predict_ms;
  double predict_ms;
  bool has_step_ms;
  double step_ms;
  bool has_trial;
  int64_t trial;
  /* Why a run hook ended the episode, NULL when none did. Read from a result, it is
   * borrowed from that result. */
  const char* end_reason;
} RLMeshEpisodeResult;
#define RLMESH_EPISODE_RESULT_MIN_SIZE sizeof(RLMeshEpisodeResult)
#define RLMESH_EPISODE_RESULT_INIT \
  {sizeof(RLMeshEpisodeResult),    \
   0,                              \
   false,                          \
   0,                              \
   0,                              \
   0.0,                            \
   false,                          \
   false,                          \
   false,                          \
   false,                          \
   0.0,                            \
   false,                          \
   0.0,                            \
   false,                          \
   0.0,                            \
   false,                          \
   0,                              \
   NULL}
RLMESH_API RLMeshStatus rlmesh_episode_result_repr(const RLMeshEpisodeResult* episode_result,
                                                   RLMeshBytes* out);
/* One measured time of a run, in `unit`. Read from a result, its texts are borrowed from that
 * result. */
typedef struct RLMeshTelemetryRow {
  size_t struct_size;
  const char* op;
  const char* component;
  const char* metric;
  const char* unit;
  int64_t count;
  double avg;
  double p50;
  double p95;
  double p99;
} RLMeshTelemetryRow;
#define RLMESH_TELEMETRY_ROW_MIN_SIZE sizeof(RLMeshTelemetryRow)
#define RLMESH_TELEMETRY_ROW_INIT \
  {sizeof(RLMeshTelemetryRow), NULL, NULL, NULL, NULL, 0, 0.0, 0.0, 0.0, 0.0}
typedef struct RLMeshRunResultOptions {
  size_t struct_size;
  const RLMeshEpisodeResult* const* episodes;
  size_t episodes_len;
  const RLMeshTelemetryRow* const* telemetry;
  size_t telemetry_len;
  const RLMeshAdvisory* const* advisories;
  size_t advisories_len;
  const char* stop_reason;         /* NULL = none; copied */
  const RLMeshClockSummary* clock; /* NULL = none; copied */
} RLMeshRunResultOptions;
#define RLMESH_RUN_RESULT_OPTIONS_MIN_SIZE sizeof(RLMeshRunResultOptions)
#define RLMESH_RUN_RESULT_OPTIONS_INIT \
  {sizeof(RLMeshRunResultOptions), NULL, 0, NULL, 0, NULL, 0, NULL, NULL}
RLMESH_API RLMeshStatus rlmesh_run_result_new(const RLMeshRunResultOptions* options,
                                              RLMeshRunResult** out);
RLMESH_API void rlmesh_run_result_free(RLMeshRunResult* run_result);
RLMESH_API size_t rlmesh_run_result_episodes_len(const RLMeshRunResult* run_result);
RLMESH_API int64_t rlmesh_run_result_total_steps(const RLMeshRunResult* run_result);
RLMESH_API double rlmesh_run_result_mean_reward(const RLMeshRunResult* run_result);
/* An env reports success as a bool in its info, under "success" or "is_success". An episode that
 * reports none counts as a failure; false when no episode reports one. */
RLMESH_API bool rlmesh_run_result_success_rate(const RLMeshRunResult* run_result, double* out);
/* Why a run hook stopped the run; *out_has is false when none did. */
RLMESH_API RLMeshStatus rlmesh_run_result_stop_reason(const RLMeshRunResult* run_result,
                                                      bool* out_has, RLMeshBytes* out);
/* The clock the run followed; *out_has is false, with *out untouched, for a result without
 * one, such as a binding's. note and transport are borrowed from the result. */
RLMESH_API RLMeshStatus rlmesh_run_result_clock(const RLMeshRunResult* run_result, bool* out_has,
                                                RLMeshClockSummary* out);
RLMESH_API RLMeshStatus rlmesh_run_result_episodes_get(const RLMeshRunResult* run_result, size_t i,
                                                       RLMeshEpisodeResult* out);
RLMESH_API size_t rlmesh_run_result_telemetry_len(const RLMeshRunResult* run_result);
RLMESH_API RLMeshStatus rlmesh_run_result_telemetry_get(const RLMeshRunResult* run_result, size_t i,
                                                        RLMeshTelemetryRow* out);
RLMESH_API RLMeshStatus rlmesh_run_result_format_telemetry(const RLMeshRunResult* run_result,
                                                           RLMeshBytes* out);
RLMESH_API RLMeshStatus rlmesh_run_result_repr(const RLMeshRunResult* run_result, RLMeshBytes* out);
/* The labels of the one workload rlmesh_run_result_save writes. */
typedef struct RLMeshRunResultSaveOptions {
  size_t struct_size;
  const char* model;         /* NULL = "model"; copied. */
  const char* env;           /* NULL = "env"; copied. */
  const RLMeshValue* config; /* NULL = None, else a dict; copied. */
} RLMeshRunResultSaveOptions;
#define RLMESH_RUN_RESULT_SAVE_OPTIONS_MIN_SIZE sizeof(RLMeshRunResultSaveOptions)
#define RLMESH_RUN_RESULT_SAVE_OPTIONS_INIT \
  {sizeof(RLMeshRunResultSaveOptions), "model", "env", NULL}
/* Writes the result as an rlmesh.result.v1 bundle (a folder, or a zip when
 * path ends .zip) and returns its path in out. */
RLMESH_API RLMeshStatus rlmesh_run_result_save(
    const RLMeshRunResult* run_result, const char* path,
    const RLMeshRunResultSaveOptions* options /* NULL = INIT */, RLMeshBytes* out);
/* Reads an rlmesh.result.v1 bundle, or a folder of them, back as one model's
 * result (as RunResult::load); *out is freed with rlmesh_run_result_free. */
RLMESH_API RLMeshStatus rlmesh_run_result_load(const char* path, RLMeshRunResult** out);

/* What a hook can read of its run. A clone may outlive the callback it was lent to. */
typedef struct RLMeshFrameSources RLMeshFrameSources;
RLMESH_API RLMeshRunContext* rlmesh_run_context_clone(const RLMeshRunContext* run_context);
RLMESH_API void rlmesh_run_context_free(RLMeshRunContext* run_context);
RLMESH_API RLMeshStatus rlmesh_run_context_contract(const RLMeshRunContext* run_context,
                                                    RLMeshEnvContract** out);
RLMESH_API RLMeshStatus rlmesh_run_context_num_envs(const RLMeshRunContext* run_context,
                                                    uint64_t* out);
typedef struct RLMeshStepEvent {
  size_t struct_size;
  int64_t episode;
  bool has_seed;
  int64_t seed;
  int64_t step;
  const RLMeshValue* observation; /* what the action was predicted from */
  const RLMeshValue* action;
  double reward; /* this and what follows are the step's result */
  bool terminated;
  bool truncated;
  const RLMeshValue* info;
  double predict_ms;
  double step_ms;
  const RLMeshRunContext* context;
  /* The observation the step returned when it ended the episode (terminated or truncated):
   * the episode's final observation, which no action follows. NULL on every other step. */
  const RLMeshValue* final_observation;
} RLMeshStepEvent;
#define RLMESH_STEP_EVENT_MIN_SIZE offsetof(RLMeshStepEvent, final_observation)
#define RLMESH_STEP_EVENT_INIT \
  {sizeof(RLMeshStepEvent),    \
   0,                          \
   false,                      \
   0,                          \
   0,                          \
   NULL,                       \
   NULL,                       \
   0.0,                        \
   false,                      \
   false,                      \
   NULL,                       \
   0.0,                        \
   0.0,                        \
   NULL,                       \
   NULL}
/* What a hook asks of its run: to carry on, unless it says otherwise.
 * end_episode ends the episode there, truncated, and the run goes on to the next one. stop
 * does the same to every running episode, starts no other, and the run returns what
 * finished. Each copies reason; NULL records a default text. The last call wins. */
typedef struct RLMeshFlow RLMeshFlow;
RLMESH_API RLMeshStatus rlmesh_flow_end_episode(RLMeshFlow* flow, const char* reason);
RLMESH_API RLMeshStatus rlmesh_flow_stop(RLMeshFlow* flow, const char* reason);

/* flow is lent for the callback and never NULL; a nonzero return discards it. From
 * on_run_start a stop ends the run before its first episode, and from on_episode_end
 * before the next one; ending an episode from either is RLMESH_ERR_RUNTIME. */
typedef struct RLMeshRunHooksVtable {
  size_t struct_size;
  RLMeshStatus (*on_run_start)(void* user_data, const RLMeshRunContext* context, RLMeshFlow* flow);
  RLMeshStatus (*on_episode_start)(void* user_data, int64_t episode, const int64_t* seed,
                                   RLMeshFlow* flow);
  RLMeshStatus (*on_step)(void* user_data, const RLMeshStepEvent* event, RLMeshFlow* flow);
  RLMeshStatus (*on_episode_end)(void* user_data, const RLMeshEpisodeResult* result,
                                 RLMeshFlow* flow);
  RLMeshStatus (*on_run_end)(void* user_data, const RLMeshRunResult* result);
  void (*free_user_data)(void* user_data);
} RLMeshRunHooksVtable;
#define RLMESH_RUN_HOOKS_VTABLE_MIN_SIZE sizeof(RLMeshRunHooksVtable)
#define RLMESH_RUN_HOOKS_VTABLE_INIT \
  {sizeof(RLMeshRunHooksVtable), NULL, NULL, NULL, NULL, NULL, NULL}
RLMESH_API RLMeshStatus rlmesh_run_hooks_new(const RLMeshRunHooksVtable* run_hooks_vtable,
                                             void* user_data, RLMeshRunHooks** out);
RLMESH_API void rlmesh_run_hooks_free(RLMeshRunHooks* run_hooks);
/* Call one hook yourself, to pass on what your own hook received. What it asks replaces *flow;
 * NULL drops it. */
RLMESH_API RLMeshStatus rlmesh_run_hooks_on_run_start(RLMeshRunHooks* hooks,
                                                      const RLMeshRunContext* context,
                                                      RLMeshFlow* flow);
RLMESH_API RLMeshStatus rlmesh_run_hooks_on_episode_start(RLMeshRunHooks* hooks, int64_t episode,
                                                          const int64_t* seed, RLMeshFlow* flow);
RLMESH_API RLMeshStatus rlmesh_run_hooks_on_step(RLMeshRunHooks* hooks,
                                                 const RLMeshStepEvent* event, RLMeshFlow* flow);
RLMESH_API RLMeshStatus rlmesh_run_hooks_on_episode_end(RLMeshRunHooks* hooks,
                                                        const RLMeshEpisodeResult* result,
                                                        RLMeshFlow* flow);
RLMESH_API RLMeshStatus rlmesh_run_hooks_on_run_end(RLMeshRunHooks* hooks,
                                                    const RLMeshRunResult* result);

/* A number other than 0 needs no has_ flag, in this and every options struct. suites and
 * post_quantum_integrity are as in RLMeshServeOptions, for the connection to an env reached by
 * address. max_episode_seconds may be infinite: no limit. */
typedef struct RLMeshRunOptions {
  size_t struct_size;
  const int64_t* seeds;
  size_t seeds_len;
  RLMeshRunHooks* hooks;
  const RLMeshExtCancelToken* cancel;
  uint64_t episodes;
  uint64_t max_episode_steps;
  double max_episode_seconds;
  uint64_t trial_index_base;
  bool has_episodes;
  bool has_max_episode_steps;
  bool has_max_episode_seconds;
  bool close_env;
  bool has_trust_entrypoints;
  bool trust_entrypoints;
  bool post_quantum_integrity;
  uint8_t _reserved[1];
  const char* instruction;  /* NULL = None; copied. */
  const RLMeshClock* clock; /* NULL = RLMESH_CLOCK_INIT; copied. */
  const char* const* suites;
  size_t suites_len;
} RLMeshRunOptions;
#define RLMESH_RUN_OPTIONS_MIN_SIZE sizeof(RLMeshRunOptions)
#define RLMESH_RUN_OPTIONS_INIT \
  {sizeof(RLMeshRunOptions),    \
   NULL,                        \
   0,                           \
   NULL,                        \
   NULL,                        \
   0,                           \
   0,                           \
   0.0,                         \
   0,                           \
   false,                       \
   false,                       \
   false,                       \
   false,                       \
   false,                       \
   false,                       \
   false,                       \
   {0},                         \
   NULL,                        \
   NULL,                        \
   NULL,                        \
   0}
/* NULL options means INIT; zero-initialized options are refused. Result remains
 * NULL on failure. */
RLMESH_API RLMeshStatus rlmesh_run(RLMeshModelTarget model, RLMeshEnvTarget env,
                                   const RLMeshRunOptions* options, RLMeshRunResult** out);

/* A model bound to one env and stepped by hand.
 * Binding connects: an address or EnvServer is dialed, and a local env or
 * factory is served in this process, its callbacks running only on the
 * thread calling the binding. A multi-lane env is refused.
 * A local env or factory stays busy until the binding is freed. Close ends the
 * episode and closes a factory's env (a local env or EnvServer only under
 * close_env); it never closes the model. */
typedef struct RLMeshBinding RLMeshBinding;
typedef struct RLMeshBindOptions {
  size_t struct_size;
  /* How many actions of each predicted chunk play before the model
   * is asked again. Unset: the model's own cadence, else the env's chunk, else 1. */
  uint32_t replan_every;
  bool has_replan_every;
  bool close_env;
  bool post_quantum_integrity; /* this and suites: as in RLMeshRunOptions */
  uint8_t _reserved[1];
  /* NULL = none. The binding is their run context, an episode reset over before it
   * ended counts as truncated, and on_run_end fires at close. A hook that ends the episode makes
   * the binding done, and one that stops the run does the same and leaves the binding open. */
  RLMeshRunHooks* hooks;
  const char* const* suites;
  size_t suites_len;
} RLMeshBindOptions;
#define RLMESH_BIND_OPTIONS_MIN_SIZE sizeof(RLMeshBindOptions)
#define RLMESH_BIND_OPTIONS_INIT \
  {sizeof(RLMeshBindOptions), 0, false, false, false, {0}, NULL, NULL, 0}
RLMESH_API RLMeshStatus rlmesh_bind(RLMeshModelTarget model, RLMeshEnvTarget target,
                                    const RLMeshBindOptions* options /* NULL = INIT */,
                                    RLMeshBinding** out);
/* Ends the live episode and starts the next; options (a dict, NULL = None)
 * reach the env's reset over the model's own reset options. */
RLMESH_API RLMeshStatus rlmesh_binding_reset(RLMeshBinding* binding, const int64_t* seed,
                                             const RLMeshValue* options,
                                             RLMeshValue** out_observation, RLMeshValue** out_info);
/* Steps under action, or the model's when action is NULL. */
RLMESH_API RLMeshStatus rlmesh_binding_step(RLMeshBinding* binding, const RLMeshValue* action,
                                            RLMeshValue** out_observation, double* out_reward,
                                            bool* out_terminated, bool* out_truncated,
                                            RLMeshValue** out_info);
/* True until the first reset and after an episode ends. */
RLMESH_API RLMeshStatus rlmesh_binding_done(const RLMeshBinding* binding, bool* out);
RLMESH_API RLMeshStatus rlmesh_binding_contract(RLMeshBinding* binding, RLMeshEnvContract** out);
RLMESH_API RLMeshStatus rlmesh_binding_num_envs(RLMeshBinding* binding, uint64_t* out);
RLMESH_API RLMeshStatus rlmesh_binding_render_mode(RLMeshBinding* binding, RLMeshBytes* out);
/* The env's rendered frame, or a None value. */
RLMESH_API RLMeshStatus rlmesh_binding_render(RLMeshBinding* binding, RLMeshValue** out);
RLMESH_API RLMeshStatus rlmesh_binding_close(RLMeshBinding* binding);
/* NULL no-op; closes a binding still open. */
RLMESH_API void rlmesh_binding_free(RLMeshBinding* binding);

/* ---- Remote clients ----------------------------------------------------- */

typedef struct RLMeshRemoteEnv RLMeshRemoteEnv;
typedef struct RLMeshRemoteVectorEnv RLMeshRemoteVectorEnv;

typedef struct RLMeshRemoteEnvOptions {
  size_t struct_size;
  const char* address;
  bool has_connect_timeout_seconds;
  double connect_timeout_seconds;
  bool has_request_timeout_seconds;
  double request_timeout_seconds;
  const char* const* suites; /* this and post_quantum_integrity: as in RLMeshRunOptions */
  size_t suites_len;
  bool post_quantum_integrity;
  uint8_t _reserved[sizeof(size_t) - 1];
} RLMeshRemoteEnvOptions;
#define RLMESH_REMOTE_ENV_OPTIONS_MIN_SIZE sizeof(RLMeshRemoteEnvOptions)
#define RLMESH_REMOTE_ENV_OPTIONS_INIT \
  {sizeof(RLMeshRemoteEnvOptions), NULL, false, 0.0, false, 0.0, NULL, 0, false, {0}}

RLMESH_API RLMeshStatus rlmesh_remote_env_new(const RLMeshRemoteEnvOptions* options,
                                              RLMeshRemoteEnv** out);
RLMESH_API RLMeshStatus rlmesh_remote_vector_env_new(const RLMeshRemoteEnvOptions* options,
                                                     RLMeshRemoteVectorEnv** out);
RLMESH_API RLMeshStatus rlmesh_remote_env_address(const RLMeshRemoteEnv* remote_env,
                                                  RLMeshBytes* out);
RLMESH_API const RLMeshEnvContract* rlmesh_remote_env_env_contract(
    const RLMeshRemoteEnv* remote_env);
RLMESH_API const RLMeshValue* rlmesh_remote_env_metadata(const RLMeshRemoteEnv* remote_env);
RLMESH_API const RLMeshSpace* rlmesh_remote_env_observation_space(
    const RLMeshRemoteEnv* remote_env);
RLMESH_API const RLMeshSpace* rlmesh_remote_env_action_space(const RLMeshRemoteEnv* remote_env);
RLMESH_API RLMeshStatus rlmesh_remote_env_cancel_handle(const RLMeshRemoteEnv* remote_env,
                                                        RLMeshExtCancelToken** out);
RLMESH_API RLMeshStatus rlmesh_remote_env_render(RLMeshRemoteEnv* remote_env, uint64_t env_index,
                                                 RLMeshValue** out_frame);
RLMESH_API RLMeshStatus rlmesh_remote_env_close(RLMeshRemoteEnv* remote_env);
RLMESH_API void rlmesh_remote_env_free(RLMeshRemoteEnv* remote_env);
RLMESH_API RLMeshStatus
rlmesh_remote_vector_env_address(const RLMeshRemoteVectorEnv* remote_vector_env, RLMeshBytes* out);
RLMESH_API const RLMeshEnvContract* rlmesh_remote_vector_env_env_contract(
    const RLMeshRemoteVectorEnv* remote_vector_env);
RLMESH_API const RLMeshValue* rlmesh_remote_vector_env_metadata(
    const RLMeshRemoteVectorEnv* remote_vector_env);
RLMESH_API const RLMeshSpace* rlmesh_remote_vector_env_observation_space(
    const RLMeshRemoteVectorEnv* remote_vector_env);
RLMESH_API const RLMeshSpace* rlmesh_remote_vector_env_action_space(
    const RLMeshRemoteVectorEnv* remote_vector_env);
RLMESH_API RLMeshStatus rlmesh_remote_vector_env_cancel_handle(
    const RLMeshRemoteVectorEnv* remote_vector_env, RLMeshExtCancelToken** out);
RLMESH_API RLMeshStatus rlmesh_remote_vector_env_render(RLMeshRemoteVectorEnv* remote_vector_env,
                                                        uint64_t env_index,
                                                        RLMeshValue** out_frame);
RLMESH_API RLMeshStatus rlmesh_remote_vector_env_close(RLMeshRemoteVectorEnv* remote_vector_env);
RLMESH_API void rlmesh_remote_vector_env_free(RLMeshRemoteVectorEnv* remote_vector_env);
RLMESH_API uint64_t
rlmesh_remote_vector_env_num_envs(const RLMeshRemoteVectorEnv* remote_vector_env);
RLMESH_API RLMeshStatus rlmesh_remote_env_reset(RLMeshRemoteEnv* remote_env, const int64_t* seed,
                                                const RLMeshValue* options,
                                                RLMeshValue** out_observation,
                                                RLMeshValue** out_info);
RLMESH_API RLMeshStatus rlmesh_remote_env_step(RLMeshRemoteEnv* remote_env,
                                               const RLMeshValue* action,
                                               RLMeshValue** out_observation, double* out_reward,
                                               bool* out_terminated, bool* out_truncated,
                                               RLMeshValue** out_info);
RLMESH_API RLMeshStatus rlmesh_remote_vector_env_reset(RLMeshRemoteVectorEnv* remote_vector_env,
                                                       const int64_t* seed, size_t seed_len,
                                                       const RLMeshValue* options,
                                                       RLMeshValue** out_observation,
                                                       RLMeshValue** out_info);
/* A short capacity fails before I/O and leaves ALL outputs untouched. */
RLMESH_API RLMeshStatus rlmesh_remote_vector_env_step(RLMeshRemoteVectorEnv* remote_vector_env,
                                                      const RLMeshValue* actions,
                                                      RLMeshValue** out_observation,
                                                      double* out_rewards, bool* out_terminated,
                                                      bool* out_truncated, size_t capacity,
                                                      size_t* out_len, RLMeshValue** out_info);

/* Reads one role ("text/instruction") of an observation the env returned, by the env's tags. */
RLMESH_API RLMeshStatus rlmesh_binding_read(RLMeshBinding* binding, const RLMeshValue* observation,
                                            const char* role, RLMeshValue** out);
RLMESH_API RLMeshStatus rlmesh_run_context_read(const RLMeshRunContext* context,
                                                const RLMeshValue* observation, const char* role,
                                                RLMeshValue** out);
/* The cameras a run can record: the image roles of an observation, and the env's own render. A
 * render after its binding is freed is RLMESH_ERR_RUNTIME; *out_has is false for an env that
 * renders nothing. */
RLMESH_API RLMeshStatus rlmesh_binding_frame_sources(RLMeshBinding* binding,
                                                     RLMeshFrameSources** out);
RLMESH_API RLMeshStatus rlmesh_run_context_frame_sources(const RLMeshRunContext* run_context,
                                                         RLMeshFrameSources** out);
RLMESH_API size_t rlmesh_frame_sources_roles_len(const RLMeshFrameSources* frame_sources);
RLMESH_API RLMeshStatus rlmesh_frame_sources_roles_get(const RLMeshFrameSources* frame_sources,
                                                       size_t i, RLMeshBytes* out);
RLMESH_API RLMeshStatus rlmesh_frame_sources_render_label(const RLMeshFrameSources* frame_sources,
                                                          RLMeshBytes* out, bool* out_has);
RLMESH_API RLMeshStatus rlmesh_frame_sources_render(const RLMeshFrameSources* frame_sources,
                                                    RLMeshValue** out, bool* out_has);
RLMESH_API void rlmesh_frame_sources_free(RLMeshFrameSources* frame_sources);
RLMESH_API size_t rlmesh_run_result_advisories_len(const RLMeshRunResult* run_result);
RLMESH_API RLMeshStatus rlmesh_run_result_advisories_get(const RLMeshRunResult* run_result,
                                                         size_t i, RLMeshAdvisory* out);

/* The message of the error a callback returns, and whether the env or model can go on. A
 * callback that returns the status of an rlmesh call that failed in it needs none: that call's
 * message is the error's. */
RLMESH_API void rlmesh_callback_set_error(const char* message, bool recoverable);

/* Set this call's error as an exact class, such as ValueError or TypeError: in process
 * the failing call reports that class, its status and `message`; across the wire the
 * peer sees an environment or model failure. An environment or model class carries code
 * INTERNAL and is recoverable only as
 * RLMESH_ERROR_CLASS_RECOVERABLE_ENVIRONMENT_EXCEPTION (a recoverable model failure uses
 * rlmesh_callback_set_error). INVALID or an unknown value records
 * RLMESH_ERROR_CLASS_RLMESH_EXCEPTION. The last call before the callback returns wins. */
RLMESH_API void rlmesh_callback_set_error_class(RLMeshErrorClass error_class, const char* message);
/* An opaque host exception attached to this callback's failure, for the failing caller to take.
 * The error carries it across threads, and an untaken payload is freed once. The library never
 * reads the payload or the tag, which says whose it is. On success all outputs are
 * initialized (NULL when empty) and must be distinct writable slots. A failing call
 * does not consume the payload. A successful take transfers the deleter obligation. */
RLMESH_API void rlmesh_ext_callback_set_tagged_error_payload(void* payload,
                                                             void (*free_payload)(void* payload),
                                                             const void* tag);
RLMESH_API RLMeshStatus rlmesh_ext_last_error_take_payload_owned(
    void** out_payload, void (**out_free_payload)(void* payload), const void** out_tag);

/* ---- Recorder ------------------------------------------------------------ */

#define RLMESH_RECORDER_SCHEMA "rlmesh.result.v1"
typedef struct RLMeshRecorder RLMeshRecorder;
/* Options are copied. NULL = INIT, undersized structs are refused, reserved and
 * unknown trailing bytes must be zero. configs are DICT Values, NULL = {}.
 * Calls on one recorder serialize. Free must not overlap another call. */
typedef struct RLMeshRecorderOptions {
  size_t struct_size;
  const char* result_set_id;
  uint64_t fps;
  uint8_t quality;
  uint8_t _reserved[7];
} RLMeshRecorderOptions;
#define RLMESH_RECORDER_OPTIONS_MIN_SIZE sizeof(RLMeshRecorderOptions)
#define RLMESH_RECORDER_OPTIONS_INIT {sizeof(RLMeshRecorderOptions), NULL, 30, 60, {0}}
typedef struct RLMeshRecorderAddOptions {
  size_t struct_size;
  const char* task;
  const RLMeshValue* config;
  bool included_in_metrics;
  uint8_t _reserved[sizeof(size_t) - 1];
} RLMeshRecorderAddOptions;
#define RLMESH_RECORDER_ADD_OPTIONS_MIN_SIZE sizeof(RLMeshRecorderAddOptions)
#define RLMESH_RECORDER_ADD_OPTIONS_INIT {sizeof(RLMeshRecorderAddOptions), NULL, NULL, true, {0}}
typedef struct RLMeshRecorderCaptureOptions {
  size_t struct_size;
  const char* task;
  const RLMeshValue* config;
  const char* const* cameras;
  size_t cameras_len;
  const char* const* video_info_keys;
  size_t video_info_keys_len;
  bool included_in_metrics;
  uint8_t _reserved[sizeof(size_t) - 1];
} RLMeshRecorderCaptureOptions;
#define RLMESH_RECORDER_CAPTURE_OPTIONS_MIN_SIZE sizeof(RLMeshRecorderCaptureOptions)
#define RLMESH_RECORDER_CAPTURE_OPTIONS_INIT \
  {sizeof(RLMeshRecorderCaptureOptions), NULL, NULL, NULL, 0, NULL, 0, true, {0}}
/* NULL cameras = discover all; non-NULL/0 = metrics only. NULL video_info_keys
 * = ["video_artifact_path", "video_url"]; non-NULL/0 = empty. A nonzero count
 * with a NULL list, or a NULL list element, is refused. The hooks record a run or a binding
 * they are given to, and keep the recorder's state until they are freed. */
typedef struct RLMeshRecorderToDictOptions {
  size_t struct_size;
  const char* recorded_at;
} RLMeshRecorderToDictOptions;
#define RLMESH_RECORDER_TO_DICT_OPTIONS_MIN_SIZE sizeof(RLMeshRecorderToDictOptions)
#define RLMESH_RECORDER_TO_DICT_OPTIONS_INIT {sizeof(RLMeshRecorderToDictOptions), NULL}
typedef struct RLMeshRecorderExportOptions {
  size_t struct_size;
  const char* recorded_at;
  bool has_archive;
  bool archive;
  uint8_t _reserved[sizeof(size_t) - 2];
} RLMeshRecorderExportOptions;
#define RLMESH_RECORDER_EXPORT_OPTIONS_MIN_SIZE sizeof(RLMeshRecorderExportOptions)
#define RLMESH_RECORDER_EXPORT_OPTIONS_INIT \
  {sizeof(RLMeshRecorderExportOptions), NULL, false, false, {0}}
RLMESH_API RLMeshStatus rlmesh_recorder_new(const RLMeshRecorderOptions* options,
                                            RLMeshRecorder** out);
RLMESH_API RLMeshStatus rlmesh_recorder_add(RLMeshRecorder* recorder, const RLMeshRunResult* result,
                                            const char* model, const char* env,
                                            const RLMeshRecorderAddOptions* options);
RLMESH_API RLMeshStatus rlmesh_recorder_capture(RLMeshRecorder* recorder, const char* model,
                                                const char* env,
                                                const RLMeshRecorderCaptureOptions* options,
                                                RLMeshRunHooks** out);
/* Every workload recorded so far, as an rlmesh.result.v1 document. */
RLMESH_API RLMeshStatus rlmesh_recorder_to_dict(const RLMeshRecorder* recorder,
                                                const RLMeshRecorderToDictOptions* options,
                                                RLMeshValue** out);
/* export returns owned UTF-8 path bytes. Refused targets and I/O fail
 * with ERR_OS. After close, exporting removed staged media fails ERR_RUNTIME;
 * exporting metrics without staged media still works. */
RLMESH_API RLMeshStatus rlmesh_recorder_export(const RLMeshRecorder* recorder, const char* path,
                                               const RLMeshRecorderExportOptions* options,
                                               RLMeshBytes* out_path);
RLMESH_API RLMeshStatus rlmesh_recorder_close(RLMeshRecorder* recorder);
/* Closes with errors swallowed; NULL no-op. Captures retain the shared state. */
RLMESH_API void rlmesh_recorder_free(RLMeshRecorder* recorder);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* RLMESH_H */
