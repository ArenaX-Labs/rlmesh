# C and C++ API design

Read this before you change [`rlmesh.h`](include/rlmesh.h) or [`rlmesh.hpp`](../../cpp/include/rlmesh.hpp). It holds the rules both headers follow. The headers themselves document each call.

Python is the reference. C and C++ use its nouns, keywords, defaults and error classes. `rlmesh.hpp` is header-only and wraps the C API, so a feature reaches C first.

## Translation

| Python                      | C                                                 | C++                                            |
| --------------------------- | ------------------------------------------------- | ---------------------------------------------- |
| Class `EnvTags`             | `RLMeshEnvTags`, `rlmesh_env_tags_*`              | `EnvTags`                                      |
| Function in a module        | `rlmesh_adapters_tag`                             | `adapters::tag`                                |
| Keywords with defaults      | An options struct, passed last. NULL means `INIT` | An aggregate with member initializers          |
| `None`                      | NULL, or a false `has_<name>`                     | `std::optional`                                |
| Optional list               | Pointer and count. NULL is `None`                 | `OptionalList<T>`                              |
| `timeout_seconds: float`    | `double timeout_seconds`                          | `Duration timeout`                             |
| String from a fixed set     | An enum. 0 is `INVALID` or `UNSET`                | `enum class`                                   |
| Exception                   | `RLMeshStatus` and the thread's last error        | An exception with Python's base classes        |
| Protocol or overridden hook | A vtable. A NULL slot is not defined              | A member that a template detects               |
| Returned tuple              | Out-parameters in the same order                  | `std::tuple`, or a struct named for its fields |
| `close()`                   | `_close`, and `_free` for the handle              | `close()`, and the destructor                  |
| No counterpart in Python    | `rlmesh_ext_*`, `RLMeshExt*`                      | `rlmesh::ext`                                  |

A name that C, C++ or Rust reserves gets a trailing underscore in all three, as in `default_`.

## Sized structs

Every options struct, out-struct and vtable starts with `size_t struct_size`, and has an `_INIT` and a `_MIN_SIZE` macro.

| The caller's `struct_size`        | What the library does                                                    |
| --------------------------------- | ------------------------------------------------------------------------ |
| Below `_MIN_SIZE`, so also 0      | Refuses it with `RLMESH_ERR_INVALID_ARGUMENT`                            |
| Smaller than the library's struct | Reads the missing fields as zero. A size that ends inside a field fails  |
| Larger than the library's struct  | Accepts it when the unknown bytes are zero, else fails `RLMESH_ERR_TYPE` |

So a field you append must mean Python's default when it is zero. Pad with explicit `_reserved` members, because the library checks the bytes. Appending a field keeps `RLMESH_ABI_VERSION`. Changing a layout, an enum number or a signature, or removing a symbol, raises it.

Structs passed by value, such as `RLMeshEnvTarget`, have no size and are frozen for the ABI version.

## Ownership and callbacks

- A constructor that takes `user_data` owns it only when it returns `RLMESH_OK`. The library then calls `free_user_data` once.
- A callback returns a status. It sets its error with `rlmesh_callback_set_error` or `rlmesh_callback_set_error_class`.
- A free callback names its argument after what it frees, as in `free_payload(void* payload)`.
- The C++ wrapper carries the author's exception object through C as a tagged payload and rethrows it. A wrapper reads a payload only when the tag is its own.
- `CancelledError` derives from `std::exception` alone. A `main` that catches `std::exception` then ends on Ctrl-C, and no `catch (const RLMeshException&)` swallows it.

## C++ standard

The wrapper needs C++17 and exceptions. Its definitions are identical in C++17 and C++20, so translation units of both standards may share its types. Never branch on the standard or a feature macro inside an RLMesh definition. `cpp/tests/cpp_shape.py` checks it.

## Checks

`mise run check` compares the options structs of both headers with Python's live signatures. It fails on a missing keyword and on another default. It also checks the sized structs, the zero of each input enum, the free callbacks and the error classes (`tools/rlmesh_api_surface/tests/test_native_headers.py`).

It does not compare function names, positional parameters or their order with Python. `rlmesh.hpp` and the test programs use nearly every C function, so `mise run test:cpp` fails to compile when one is renamed or removed. Nothing reports a new Python function that C or C++ lacks.

## Not in C and C++

| Python                                                     | State                                                     |
| ---------------------------------------------------------- | --------------------------------------------------------- |
| `Clock.wall`                                               | The kind exists in C, and a run refuses it                |
| `View`, and `view` on a run or a binding                   | Missing. The native run loop has no viewer                |
| `BatchOptions`, `Model.serve(batching=)`                   | A served model batches with the defaults                  |
| `Recorder(codec=, ffmpeg=)`                                | AV1 only                                                  |
| `Model(concurrency=)`, `async def predict`                 | Missing. Overlap your own I/O in `predict_batch`          |
| `rlmesh.adapters.convert_rotation`                         | Missing                                                   |
| `edition`                                                  | Spelled `workflow_edition`                                |
| A string with U+0000 where C takes a NUL-terminated string | C++ cuts it at the NUL, apart from entrypoints. Refuse it |

## For the next ABI version

What this ABI makes hard for managed bindings and engine hosts:

- **Errors.** Give every fallible call an optional out error object. A thread-local last error must be read on the same thread before the next call, which managed runtimes cannot promise.
- **Cancellation.** Take an operation context with cancel sources and a deadline in every blocking call. Subscribe once, after the busy checks, so a refused call consumes no cancel.
- **Main-thread engines.** Let a callback answer "pending" and complete later, so no library thread waits on the engine's main thread.
- **Ownership.** Take ownership only on success, for callback outputs too.
- **Process state.** Install no signal handler and change no SIGPIPE setting unless the host asks.
- **Generated bindings.** Use blittable types only. Avoid `bool`, unions and structs by value (`rlmesh_box_new`), compound literals (`RLMESH_RANDOM_SAMPLE`), `static inline` functions and macros that call one (`RLMESH_HOST_RUNTIME_JSON` on MSVC).
- **Discovery.** Export one query that returns the ABI version and the features. An appended call is invisible to a version check.
- **Reload and shutdown.** Tie every callback, registration and subscription to a host context that shuts down within a deadline and reports what is still in flight.
