"""A member with one of our names that is not called as we call it does not compile.

usage: cpp_refused.py <compiler> <flags>...
"""

import concurrent.futures
import os
import subprocess
import sys
import tempfile

POLICY = "struct T {{ Value predict(const Value& v) {{ return v; }} {} }};\nModel made{{T{{}}}};"
CHUNKS = (
    "struct T {{ std::vector<Value> predict_chunk(const Value&, uint32_t) {{ return {{}}; }} {} }};"
    "\nModel made{{T{{}}}};"
)
ENV = """struct T {{
  Space observation_space() {{ return Discrete(2); }}
  Space action_space() {{ return Discrete(2); }}
  ResetResult reset(std::optional<int64_t>, const InfoDict&) {{ return {{}}; }}
  StepResult step(const Value&) {{ return {{}}; }}
  {}
}};
Env made{{T{{}}}};"""
VECTOR = """struct T {{
  uint64_t num_envs() {{ return 1; }}
  Space single_observation_space() {{ return Discrete(2); }}
  Space single_action_space() {{ return Discrete(2); }}
  ResetResult reset(std::optional<VectorSeed>, const InfoDict&) {{ return {{}}; }}
  VectorStepResult step(const Value&) {{ return {{}}; }}
  {}
}};
VectorEnv made{{T{{}}}};"""
FACTORY = """struct T : EnvFactory<T> {{
  MadeEnv make(const Kwargs&) {{ throw ValueError("unused"); }}
  {}
}};
T made;"""

ACCEPTED = [
    (POLICY, "void on_episode_end(std::string_view) {}"),
    (POLICY, "void on_episode_end(const std::string& id = {}) {}"),
    (POLICY, "void on_episode_end() {} void load() {} void close() {}"),
    (POLICY, "template <class I> void on_episode_end(const I&) {}"),
    (
        POLICY,
        "void load(Kwargs) {} std::optional<InfoDict> reset_options(InfoDict) { return {}; }",
    ),
    (
        POLICY,
        "static constexpr bool allow_fusion = true; static SpecArg spec() { return NO_ADAPTER; }",
    ),
    (
        POLICY,
        'static constexpr LoadKey load_keys[] = {{"weights"}}; void load(const Kwargs&) {}',
    ),
    (POLICY, "private: void load(int) {} int close = 0; std::string id;"),
    (CHUNKS, "static constexpr std::optional<uint32_t> native_chunk = 8;"),
    (
        ENV,
        "std::string id() const { return {}; } std::optional<Value> render() { return {}; }",
    ),
    (ENV, "void plan(Span<const Value>) {} static void close() {}"),
    (VECTOR, "std::optional<std::string> render_mode() { return {}; }"),
    (
        FACTORY,
        "void prepare() {} static std::vector<TagParam> tag_params() { return {}; }",
    ),
]
REFUSED = [
    (POLICY, "void on_episode_end(std::string_view&) {}", "on_episode_end must"),
    (POLICY, "template <class I> void on_episode_end(I&) {}", "on_episode_end must"),
    (POLICY, "void on_episode_end(int) {}", "on_episode_end must"),
    (POLICY, "void load(Kwargs&) {}", "load must"),
    (POLICY, "template <class K> void load(K&) {}", "load must"),
    (
        POLICY,
        "std::optional<InfoDict> reset_options() { return {}; }",
        "reset_options must",
    ),
    (
        POLICY,
        "std::optional<InfoDict> reset_options(InfoDict&) { return {}; }",
        "reset_options must",
    ),
    (POLICY, "void close(int) {}", "close must"),
    (POLICY, "SpecArg spec() { return {}; }", "spec must"),
    (POLICY, "static bool allow_fusion() { return false; }", "allow_fusion must"),
    (POLICY, "bool allow_fusion = true;", "allow_fusion must"),
    (
        POLICY,
        "static std::array<LoadKey, 1> load_keys() { return {}; }",
        "load_keys must",
    ),
    (
        POLICY,
        "std::optional<uint32_t> loaded_native_chunk = 1;",
        "loaded_native_chunk must",
    ),
    (
        POLICY,
        "std::optional<uint32_t> loaded_execution_horizon(int) { return {}; }",
        "loaded_execution_horizon must",
    ),
    (POLICY, "Value preprocess(Value& v) { return v; }", "preprocess must"),
    (POLICY, "template <class V> void preprocess(const V&) {}", "preprocess must"),
    (
        POLICY,
        "template <class V> void predict_batch(const V&) {}",
        "predict_batch must",
    ),
    (
        POLICY,
        "std::vector<Value> predict_chunk(int) { return {}; }",
        "predict_chunk must",
    ),
    (CHUNKS, "static constexpr uint32_t native_chunk = 8;", "native_chunk must"),
    (CHUNKS, "std::optional<uint32_t> native_chunk = 8;", "native_chunk must"),
    (
        CHUNKS,
        "static std::optional<uint32_t> native_chunk() { return 8; }",
        "native_chunk must",
    ),
    (ENV, 'std::string id = "Cart-v0";', "id must"),
    (ENV, "std::string render_mode(int) { return {}; }", "render_mode must"),
    (ENV, "Metadata metadata;", "metadata must"),
    (ENV, "std::optional<Value> render(int) { return {}; }", "render must"),
    (ENV, "void close(bool) {}", "close must"),
    (ENV, "void plan(std::vector<Value>&) {}", "plan must"),
    (ENV, "EnvTags tags();", "an env's tags are an option of its server"),
    (VECTOR, "void close(bool) {}", "close must"),
    (VECTOR, "void plan(Span<const Value>) {}", "a vector env is never asked to plan"),
    (FACTORY, "void prepare(int) {}", "prepare must"),
    (FACTORY, "void close(int) {}", "close must"),
    (FACTORY, "std::optional<EnvTags> tags() { return {}; }", "tags must"),
    (FACTORY, "std::vector<TagParam> tag_params() { return {}; }", "tag_params must"),
    (
        FACTORY,
        "std::vector<std::string> reset_options() { return {}; }",
        "reset_options must",
    ),
    (
        FACTORY,
        "static std::optional<EnvTags> tags_for() { return {}; }",
        "tags_for must",
    ),
    (
        FACTORY,
        "static std::vector<Variant> enumerate_variants() { return {}; }",
        "enumerate_variants must",
    ),
]
NAMES = """#include <rlmesh.hpp>
using namespace rlmesh;
using namespace rlmesh::types;
using rlmesh::adapters::EnvTags;
using rlmesh::spaces::Discrete;
using rlmesh::spaces::Space;
"""


def compiled(program):
    """Whether the program compiles, and what the compiler says."""
    with tempfile.TemporaryDirectory() as folder:
        result = subprocess.run(
            [
                *sys.argv[1].split(),
                *sys.argv[2:],
                "-c",
                "-x",
                "c++",
                "-",
                "-o",
                folder + "/a.o",
            ],
            input=NAMES + program,
            capture_output=True,
            text=True,
        )
    return result.returncode == 0, result.stderr


accepted = "\n".join(
    f"namespace accepted_{i} {{\n{program.format(member)}\n}}"
    for i, (program, member) in enumerate(ACCEPTED)
)
ok, said = compiled(accepted)
wrong = [] if ok else [f"a member that is called was refused:\n{said}"]
with concurrent.futures.ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
    results = pool.map(
        compiled, [program.format(member) for program, member, _ in REFUSED]
    )
    for (_, member, message), (ok, said) in zip(REFUSED, results, strict=True):
        if ok:
            wrong.append(f"accepted: {member}")
        elif not any("error" in line and message in line for line in said.splitlines()):
            wrong.append(f"no error says {message!r}: {member}\n{said}")
if wrong:
    raise SystemExit("\n".join(wrong))
print(f"{len(REFUSED)} members refused by name, {len(ACCEPTED)} accepted")
