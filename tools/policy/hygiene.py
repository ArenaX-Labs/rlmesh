"""check:policy's rules over test code and no-IO code, counted by reading files.

Every rule is a function of a file's path and text, so its tests feed it
strings. Nothing here builds, runs or imports the code it reads, and every
rule is a heuristic over masked Rust source or the Python syntax tree.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import PurePosixPath

INLINE_TESTS_MAX = 200
TEST_MODULE = "tests"
HELPER_MODULE = "testing"

RUST_LITERAL = re.compile(
    r"(?=[/\"'bcr])(?:"
    r"//[^\n]*"
    r"|/\*.*?\*/"
    r'|\b[bc]?r(#*)".*?"\1'
    r'|[bc]?"(?:[^"\\]|\\.)*"'
    r"|'(?:[^'\\\n]|\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F]{1,6}\}|.))')",
    re.DOTALL,
)
TEST_CFG_TEXT = re.compile(r"cfg\([^)\]]*\btest\b")
IGNORE_TEXT = re.compile(r"#\[\s*(?:ignore|cfg_attr)")
RUST_TIMING_TEXT = re.compile(r"elapsed|Instant|duration_since")
NOT_NEWLINE = re.compile(r"[^\n]")
OPENING = re.compile(r"[{(\[;]")
BRACKET_PAIRS = {
    opening: re.compile(f"[{re.escape(opening + close)}]")
    for opening, close in {"{": "}", "(": ")", "[": "]"}.items()
}
CFG = re.compile(r"#\[cfg\((?P<pred>[^\]]*)\)\]")
NOT_CFG = re.compile(r"not\s*\([^)]*\)")
OUTER_ATTRIBUTE = re.compile(r"\s*#\[[^\]]*\]")
MOD_ITEM = re.compile(
    r"\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+(?P<name>\w+)\s*(?P<end>[;{])"
)
FN_ITEM = re.compile(
    r"\bfn\s+(?P<name>\w+)\s*(?:<[^{;]*?>)?\s*\([^{;]*?\)\s*"
    r"(?:->\s*(?P<ret>[^{;]*?))?\s*(?:where\b[^{;]*)?\{"
)
FN_KEYWORD = re.compile(r"\bfn\b")
IGNORE_ATTR = re.compile(r"#\[\s*ignore\s*(?P<eq>=)?")
IGNORE_IN_CFG_ATTR = re.compile(r"#\[\s*cfg_attr\((?P<body>[^\]]*)\)\]")
BARE_IGNORE = re.compile(r"\bignore\s*(?:[,)]|$)")
RUST_ASSERT = re.compile(r"\b(?:debug_)?assert(?:_eq|_ne)?!\s*[(\[{]")
RUST_TIMING = re.compile(r"\.elapsed\(\)|\bInstant::now\(\)|\.duration_since\(")
RUST_ELAPSED_BINDING = re.compile(
    r"\blet\s+(?:mut\s+)?(?P<name>\w+)\s*(?::[^=;]*)?=[^;]*?\.elapsed\(\)"
)
RUST_SLEEP_PATH = re.compile(r"\b(?:thread|time)::sleep\s*\(")
RUST_SLEEP_IMPORT = re.compile(
    r"\buse\s+(?:std::thread|tokio::time)::(?:sleep\b|\{[^}]*\bsleep\b)"
)
RUST_BARE_SLEEP = re.compile(r"(?<![\w:.])sleep\s*\(")
RUST_PORT_ZERO_BIND = re.compile(
    r"\bbind\s*\(\s*(?:\(\s*[^()]*,\s*0\s*\)|\"[^\"]*:0\")"
)
RUST_RECEIVER = re.compile(r"(?<![:\w])(?P<name>[a-z_]\w*)\s*\.\s*$")
RUST_LET = re.compile(r"\s*let\s+(?:mut\s+)?(?P<name>\w+)\b")
PY_SLEEP_MODULES = ("time", "asyncio")
PY_TIMING_CALLS = {
    f"{module}{name}"
    for module in ("", "time.")
    for name in ("monotonic", "monotonic_ns", "perf_counter", "perf_counter_ns")
} | {"time.time", "time.time_ns"}
PY_SKIP_TEXT = re.compile(r"\bskip(?:if)?\b")
PY_TIMING_TEXT = re.compile(r"monotonic|perf_counter|\btime\.time|elapsed")
PY_SOCKET_PROBES = {"bind", "getsockname", "close", "setsockopt"}
RUST_IO_CRATES = (
    r"(?:tokio|zenoh|mio|socket2|tonic|hyper|async_std|getrandom|libc)(?:_\w+)?"
)
RUST_IO_MODULES = r"thread|net|fs|process|env"
RUST_IO = re.compile(
    rf"\b(?P<crate>{RUST_IO_CRATES})\s*::"
    rf"|\b(?:use|crate)\s+(?P<used>{RUST_IO_CRATES})\b"
    rf"|\bstd\s*::\s*(?P<std>{RUST_IO_MODULES})\b"
    rf"|\bstd\s*::\s*\{{[^}}]*?\b(?P<grouped>{RUST_IO_MODULES})\b"
    r"|\b(?P<clock>Instant|SystemTime|UNIX_EPOCH)\b"
    r"|(?<![\w:])(?P<thread>thread)\s*::"
    r"|\b(?P<async>async)\b"
    r"|\.\s*(?P<await>await)\b"
)
NO_IO_FIX = "take the time as `now_ns`, return an `Output` for the IO half to perform"


@dataclass(frozen=True, order=True)
class Hit:
    """One violation, or one counted line, at a file and line."""

    path: str
    line: int
    what: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.what}"


@lru_cache(maxsize=2)
def rust_mask(text: str) -> str:
    """text with comments and string and char literals blanked, offsets and lines kept."""
    return RUST_LITERAL.sub(_blank_literal, text)


def _blank_literal(match: re.Match[str]) -> str:
    literal = match.group(0)
    return NOT_NEWLINE.sub(" ", literal) if "\n" in literal else " " * len(literal)


def line_of(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def closing(masked: str, at: int) -> int | None:
    """Offset of the bracket that closes the first `{`, `(` or `[` at or after at.

    None when a `;` comes first (`mod tests;`) or nothing closes it.
    """
    match = OPENING.search(masked, at)
    if match is None or match.group(0) == ";":
        return None
    opening = match.group(0)
    depth = 0
    for bracket in BRACKET_PAIRS[opening].finditer(masked, match.start()):
        depth += 1 if bracket.group(0) == opening else -1
        if depth == 0:
            return bracket.start()
    return None


@dataclass(frozen=True)
class TestModule:
    """A `mod` gated on `cfg(test)`, its offsets and its inline length (None for `mod x;`)."""

    name: str
    line: int
    inline_lines: int | None
    start: int
    end: int


def cfg_test_modules(masked: str) -> list[TestModule]:
    modules: list[TestModule] = []
    for attr in CFG.finditer(masked):
        if not re.search(r"\btest\b", NOT_CFG.sub("", attr.group("pred"))):
            continue
        at = attr.end()
        while match := OUTER_ATTRIBUTE.match(masked, at):
            at = match.end()
        item = MOD_ITEM.match(masked, at)
        if item is None:
            continue
        line = line_of(masked, item.start("name"))
        if item.group("end") == ";":
            modules.append(
                TestModule(item.group("name"), line, None, attr.start(), item.end())
            )
            continue
        end = closing(masked, item.start("end"))
        end = len(masked) - 1 if end is None else end
        modules.append(
            TestModule(
                item.group("name"),
                line,
                line_of(masked, end) - line + 1,
                attr.start(),
                end + 1,
            )
        )
    return modules


def rust_test_file(in_crate: PurePosixPath) -> bool:
    """A Rust file, by its path inside its crate, that only test builds compile."""
    parts = in_crate.parts
    if parts[:1] == ("tests",):
        return True
    if parts[:1] != ("src",):
        return False
    stem = in_crate.stem
    return (
        TEST_MODULE in parts[1:-1]
        or HELPER_MODULE in parts[1:-1]
        or stem in (TEST_MODULE, HELPER_MODULE)
        or stem.endswith("_tests")
    )


def rust_layout(path: str, in_crate: PurePosixPath, text: str) -> list[Hit]:
    """A `src` file's unit tests are one `cfg(test)` module named `tests`.

    Inline it is under INLINE_TESTS_MAX lines, else a sibling `tests.rs` or
    `tests/`; no `*_tests.rs` files. `testing` helper modules are allowed.
    """
    if in_crate.parts[:1] != ("src",):
        return []
    if in_crate.name.endswith("_tests.rs"):
        if TEST_MODULE in in_crate.parts:
            fix = f"rename it `{in_crate.name.removesuffix('_tests.rs')}.rs`"
        else:
            parent = in_crate.with_name(in_crate.name.removesuffix("_tests.rs"))
            fix = f"make it `{parent.name}/tests.rs`, the `tests` module of {parent.name}.rs"
        return [Hit(path, 1, f"a `*_tests.rs` file: {fix}")]
    if rust_test_file(in_crate) or not TEST_CFG_TEXT.search(text):
        return []
    hits: list[Hit] = []
    seen = False
    sibling = f"{in_crate.stem}/tests.rs"
    for module in cfg_test_modules(rust_mask(text)):
        if module.name == HELPER_MODULE:
            continue
        if module.name != TEST_MODULE or seen:
            name = f"`{module.name}`" if module.name != TEST_MODULE else "`tests`"
            hits.append(
                Hit(
                    path,
                    module.line,
                    f"a second test module {name}: move its tests into the file's one "
                    "`tests` module",
                )
            )
            continue
        seen = True
        if module.inline_lines is not None and module.inline_lines >= INLINE_TESTS_MAX:
            hits.append(
                Hit(
                    path,
                    module.line,
                    f"inline `tests` module of {module.inline_lines} lines (it must be "
                    f"under {INLINE_TESTS_MAX}): move it to `{sibling}`",
                )
            )
    return hits


def rust_ignore_reasons(path: str, text: str) -> list[Hit]:
    """Each `#[ignore]` without a reason string."""
    if not IGNORE_TEXT.search(text):
        return []
    masked = rust_mask(text)
    hits: list[Hit] = []
    for match in IGNORE_ATTR.finditer(masked):
        line = line_of(masked, match.start())
        if match.group("eq") is None:
            hits.append(
                Hit(path, line, '`#[ignore]` without a reason: `#[ignore = "…"]`')
            )
        elif not text[match.end() : masked.find("]", match.end())].strip(' \n"'):
            hits.append(Hit(path, line, "`#[ignore]` with an empty reason"))
    for match in IGNORE_IN_CFG_ATTR.finditer(masked):
        if BARE_IGNORE.search(match.group("body")):
            hits.append(
                Hit(
                    path,
                    line_of(masked, match.start()),
                    "`cfg_attr(…, ignore)` without a reason",
                )
            )
    return hits


def rust_test_spans(in_crate: PurePosixPath, masked: str) -> list[tuple[int, int]]:
    """The offsets of a file's test code: all of it, or its `cfg(test)` modules."""
    if rust_test_file(in_crate):
        return [(0, len(masked))]
    return [(module.start, module.end) for module in cfg_test_modules(masked)]


def _has_tests(in_crate: PurePosixPath, text: str) -> bool:
    return rust_test_file(in_crate) or bool(TEST_CFG_TEXT.search(text))


def _within(offset: int, spans: Iterable[tuple[int, int]]) -> bool:
    return any(start <= offset < end for start, end in spans)


def _ignored_fn_spans(masked: str) -> list[tuple[int, int]]:
    spans = []
    for match in IGNORE_ATTR.finditer(masked):
        fn = FN_KEYWORD.search(masked, match.end())
        body = -1 if fn is None else masked.find("{", fn.end())
        end = None if body < 0 else closing(masked, body)
        if end is not None:
            spans.append((match.start(), end + 1))
    return spans


def rust_sleeps(path: str, in_crate: PurePosixPath, text: str) -> list[Hit]:
    """Each `thread::sleep` or `time::sleep` call in a Rust file's test code.

    A bare `sleep(` counts too in a file that imports `sleep` from `std::thread`
    or `tokio::time`.
    """
    if "sleep" not in text or not _has_tests(in_crate, text):
        return []
    masked = rust_mask(text)
    spans = rust_test_spans(in_crate, masked)
    if not spans:
        return []
    patterns = [RUST_SLEEP_PATH]
    if RUST_SLEEP_IMPORT.search(masked):
        patterns.append(RUST_BARE_SLEEP)
    lines = {
        line_of(masked, match.start())
        for pattern in patterns
        for match in pattern.finditer(masked)
        if _within(match.start(), spans)
        and not masked[max(0, match.start() - 16) : match.start()]
        .rstrip()
        .endswith("fn")
    }
    return [Hit(path, line, "sleep in test code") for line in sorted(lines)]


def rust_elapsed_assertions(path: str, in_crate: PurePosixPath, text: str) -> list[Hit]:
    """Each assertion on elapsed real time in test code, outside `#[ignore]`d tests.

    An `assert!`, `assert_eq!` or `assert_ne!` counts when its arguments call
    `.elapsed()`, `Instant::now()` or `.duration_since(`, or name a variable
    bound by `let x = ….elapsed()`. It misses a duration passed through a helper
    or a field, and counts a virtual clock's `elapsed()` too.
    """
    if not _has_tests(in_crate, text) or not RUST_TIMING_TEXT.search(text):
        return []
    masked = rust_mask(text)
    spans = rust_test_spans(in_crate, masked)
    if not spans:
        return []
    ignored = _ignored_fn_spans(masked)
    names = sorted({m.group("name") for m in RUST_ELAPSED_BINDING.finditer(masked)})
    named = re.compile(r"\b(?:" + "|".join(names) + r")\b") if names else None
    hits = []
    for match in RUST_ASSERT.finditer(masked):
        statement = masked[match.end() : masked.find(";", match.end())]
        if not RUST_TIMING.search(statement) and not (
            named and named.search(statement)
        ):
            continue
        if not _within(match.start(), spans) or _within(match.start(), ignored):
            continue
        end = closing(masked, match.end() - 1)
        args = masked[match.end() : match.end() if end is None else end]
        if RUST_TIMING.search(args) or (named is not None and named.search(args)):
            hits.append(
                Hit(path, line_of(masked, match.start()), "assertion on elapsed time")
            )
    return hits


def rust_port_helpers(path: str, in_crate: PurePosixPath, text: str) -> list[Hit]:
    """Each test function that binds port 0, returns the port and drops the socket.

    It counts a function with a return type whose body binds `…:0` or `(…, 0)`
    and reads `local_addr()`, where the bound socket is never used again: not
    bound to a name, or a name used only for `.local_addr()`. A socket moved into
    a thread, a server or the return value is kept and not counted.
    """
    if "local_addr" not in text or "bind" not in text or not _has_tests(in_crate, text):
        return []
    masked = rust_mask(text)
    spans = rust_test_spans(in_crate, masked)
    if not spans:
        return []
    hits = []
    for fn in FN_ITEM.finditer(masked):
        if not fn.group("ret") or not _within(fn.start(), spans):
            continue
        end = closing(masked, fn.end() - 1)
        span = slice(fn.end(), len(masked) if end is None else end)
        body, source = masked[span], text[span]
        if "local_addr" not in body:
            continue
        for bind in RUST_PORT_ZERO_BIND.finditer(source):
            if body[bind.start()] == " ":
                continue
            before = body[: bind.start()]
            rest = body[bind.end() :]
            statement = before[max(before.rfind(c) for c in ";{}") + 1 :]
            named = RUST_RECEIVER.search(before[-64:]) or RUST_LET.match(statement)
            if named is None:
                dropped = "local_addr" in rest.split(";", 1)[0]
            else:
                uses = re.findall(rf"\b{named.group('name')}\b(\s*\.\s*\w+)?", rest)
                dropped = bool(uses) and all(
                    use.replace(" ", "") == ".local_addr" for use in uses
                )
            if dropped:
                hits.append(
                    Hit(
                        path,
                        line_of(masked, fn.start()),
                        f"`{fn.group('name')}` returns a port it no longer holds",
                    )
                )
                break
    return hits


def no_io_covers(entry: str, path: str) -> bool:
    """A `[policy].no_io` entry covers path: the Rust file itself, or one under the directory."""
    entry = entry.rstrip("/")
    return path.endswith(".rs") and (path == entry or path.startswith(entry + "/"))


def rust_io(path: str, text: str) -> list[Hit]:
    """Each clock, thread, async or IO crate or module a Rust file uses.

    It reads code, not comments or strings: `tokio`, `zenoh` and the other IO
    crates, `std::thread`, `std::net`, `std::fs`, `std::process` and
    `std::env`, `Instant`, `SystemTime` and `UNIX_EPOCH`, `async` and `.await`.
    """
    masked = rust_mask(text)
    hits = set()
    for match in RUST_IO.finditer(masked):
        group = next(name for name, value in match.groupdict().items() if value)
        name = match.group(group)
        what = {
            "std": f"std::{name}",
            "grouped": f"std::{name}",
            "thread": "std::thread",
            "await": ".await",
        }.get(group, name)
        line = line_of(masked, match.start(group))
        hits.add(Hit(path, line, f"`{what}` in no-IO code: {NO_IO_FIX}"))
    return sorted(hits)


def python_test_file(path: PurePosixPath) -> bool:
    """A Python file of test code: under a `tests` directory, or a pytest file by name."""
    return path.suffix == ".py" and (
        "tests" in path.parts[:-1]
        or path.name == "conftest.py"
        or path.name.startswith("test_")
    )


@lru_cache(maxsize=2)
def _python_nodes(text: str) -> tuple[ast.AST, ...]:
    try:
        return tuple(_walk(ast.parse(text)))
    except SyntaxError:
        return ()


def _walk(root: ast.AST) -> list[ast.AST]:
    """root and every node under it, like `ast.walk` but a few times faster."""
    stack, nodes = [root], []
    while stack:
        node = stack.pop()
        nodes.append(node)
        for name in node._fields:
            value = getattr(node, name, None)
            if isinstance(value, ast.AST):
                stack.append(value)
            elif isinstance(value, list):
                stack.extend(item for item in value if isinstance(item, ast.AST))
    return nodes


def _dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    if isinstance(node, ast.Call):
        return _dotted(node.func)
    return ""


def python_sleeps(path: str, text: str) -> list[Hit]:
    """Each `time.sleep` or `asyncio.sleep` call, or `sleep` imported from either."""
    if "sleep" not in text:
        return []
    nodes = _python_nodes(text)
    calls = {f"{module}.sleep" for module in PY_SLEEP_MODULES}
    if any(
        isinstance(node, ast.ImportFrom)
        and node.module in PY_SLEEP_MODULES
        and any(alias.name == "sleep" and alias.asname is None for alias in node.names)
        for node in nodes
    ):
        calls.add("sleep")
    lines = {
        node.lineno
        for node in nodes
        if isinstance(node, ast.Call) and _dotted(node.func) in calls
    }
    return [Hit(path, line, "sleep in test code") for line in sorted(lines)]


def _blank(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and not str(node.value).strip()


def _has_reason(
    call: ast.Call, keywords: tuple[str, ...], position: int | None
) -> bool:
    for keyword in call.keywords:
        if keyword.arg in keywords:
            return not _blank(keyword.value)
    if position is not None and len(call.args) > position:
        return not _blank(call.args[position])
    return False


def python_skip_reasons(path: str, text: str) -> list[Hit]:
    """Each `pytest.skip`, `pytest.mark.skip` or `skipif` without a reason.

    `pytest.importorskip` is left out: pytest writes its reason, the module it
    could not import.
    """
    if not PY_SKIP_TEXT.search(text):
        return []
    nodes = _python_nodes(text)
    hits: set[Hit] = set()
    called: set[int] = set()
    for node in nodes:
        if not isinstance(node, ast.Call):
            continue
        name = _dotted(node.func)
        last = name.rsplit(".", 1)[-1]
        if last not in ("skip", "skipif") or not (
            name.startswith("pytest.") or ".mark." in name or name.startswith("mark.")
        ):
            continue
        called.add(id(node.func))
        ok = (
            _has_reason(node, ("reason", "msg"), 0)
            if last == "skip"
            else _has_reason(node, ("reason",), None)
        )
        if not ok:
            hits.add(Hit(path, node.lineno, f"`{name}` without a reason"))
    for node in nodes:
        if (
            isinstance(node, ast.Attribute)
            and node.attr in ("skip", "skipif")
            and _dotted(node.value).endswith("mark")
            and id(node) not in called
        ):
            hits.add(Hit(path, node.lineno, f"`{_dotted(node)}` without a reason"))
    return sorted(hits)


def _perf_lines(nodes: tuple[ast.AST, ...]) -> list[tuple[int, int]]:
    """The line ranges of tests marked `perf`; the whole file under `pytestmark`."""
    spans = []
    for node in nodes:
        if (
            isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "pytestmark" for t in node.targets
            )
            and any(_dotted(sub).endswith("mark.perf") for sub in _walk(node.value))
        ):
            return [(1, 1 << 30)]
        if isinstance(
            node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
        ) and any(_dotted(d).endswith("mark.perf") for d in node.decorator_list):
            spans.append((node.lineno, (node.end_lineno or node.lineno) + 1))
    return spans


def _calls_clock(node: ast.AST) -> bool:
    return any(
        isinstance(sub, ast.Call) and _dotted(sub.func) in PY_TIMING_CALLS
        for sub in _walk(node)
    )


def python_elapsed_assertions(path: str, text: str) -> list[Hit]:
    """Each `assert` on elapsed real time outside tests marked `perf`.

    An assertion counts when it calls `time.monotonic`, `time.perf_counter`,
    `time.time` or an `elapsed()` method, names a value containing `elapsed`, or
    names a variable assigned `clock() - start`. It misses a duration measured
    in a helper, or rounded, and kept under another name.
    """
    if not PY_TIMING_TEXT.search(text):
        return []
    nodes = _python_nodes(text)
    measured: set[str] = set()
    for node in nodes:
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.BinOp)
            and isinstance(node.value.op, ast.Sub)
            and _calls_clock(node.value)
        ):
            measured |= {t.id for t in node.targets if isinstance(t, ast.Name)}
    perf = _perf_lines(nodes)
    lines = set()
    for node in nodes:
        if not isinstance(node, ast.Assert) or _within(node.lineno, perf):
            continue
        test = _walk(node.test)
        callees = {id(sub.func) for sub in test if isinstance(sub, ast.Call)}
        words = {
            sub.id if isinstance(sub, ast.Name) else sub.attr
            for sub in test
            if isinstance(sub, ast.Name | ast.Attribute) and id(sub) not in callees
        } | {_dotted(sub).rsplit(".", 1)[-1] for sub in test if id(sub) in callees} & {
            "elapsed"
        }
        if (
            _calls_clock(node.test)
            or words & measured
            or any("elapsed" in word for word in words)
        ):
            lines.add(node.lineno)
    return [Hit(path, line, "assertion on elapsed time") for line in sorted(lines)]


def python_port_helpers(path: str, text: str) -> list[Hit]:
    """Each function that binds port 0, returns the port and drops the socket.

    It counts a function that calls `sock.bind((…, 0))`, uses `sock` for nothing
    but `bind`, `getsockname`, `setsockopt` and `close`, and returns or yields a
    value read from `getsockname()`.
    """
    if "getsockname" not in text:
        return []
    hits = []
    for fn in _python_nodes(text):
        if not isinstance(fn, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        body = list(_walk(fn))
        bound = {
            _dotted(node.func.value)
            for node in body
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "bind"
            and node.args
            and isinstance(node.args[0], ast.Tuple)
            and node.args[0].elts
            and isinstance(node.args[0].elts[-1], ast.Constant)
            and node.args[0].elts[-1].value == 0
        }
        if not bound:
            continue
        probed = {
            id(node.value)
            for node in body
            if isinstance(node, ast.Attribute) and node.attr in PY_SOCKET_PROBES
        }
        kept = {
            node.id
            for node in body
            if isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and node.id in bound
            and id(node) not in probed
        }
        ports = {
            target.id
            for node in body
            if isinstance(node, ast.Assign)
            and any(_dotted(sub).endswith(".getsockname") for sub in _walk(node.value))
            for target in _walk(node.targets[0])
            if isinstance(target, ast.Name)
        }
        returns_port = any(
            isinstance(node, ast.Return | ast.Yield)
            and node.value is not None
            and any(
                _dotted(sub).endswith(".getsockname")
                or (isinstance(sub, ast.Name) and sub.id in ports)
                for sub in _walk(node.value)
            )
            for node in body
        )
        if returns_port and bound - kept:
            hits.append(
                Hit(path, fn.lineno, f"`{fn.name}` returns a port it no longer holds")
            )
    return sorted(hits)


ITEM_ATTRIBUTES = r"(?P<attrs>(?:#\[[^\]]*\]\s*)*)"
VISIBILITY = r"(?:pub(?:\([^)]*\))?\s+)?"
RUST_FN = re.compile(
    ITEM_ATTRIBUTES
    + VISIBILITY
    + r"(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?\bfn\s+(?P<name>\w+)"
)
RUST_MOD = re.compile(
    ITEM_ATTRIBUTES + VISIBILITY + r"\bmod\s+(?P<name>\w+)\s*(?P<end>[;{])"
)
TEST_ATTR = re.compile(r"#\[\s*(?:\w+::)*test\b")
CFG_CALL = re.compile(r"\bcfg(?:_attr)?\s*!?\s*\(")
INNER_CFG = re.compile(r"#!\[\s*cfg\s*\(")
NOT_CALL = re.compile(r"\bnot\s*\(")
FILTER_TERM = re.compile(
    r"(?P<predicate>test|binary_id|binary|package)"
    r"\((?P<arg>/(?:[^/\\]|\\.)*/|[^()|&/]*)\)"
)


@dataclass(frozen=True)
class RustTest:
    """A test function: its target, its nextest name, its line, and whether a feature gates it."""

    kind: str
    binary: str
    name: str
    line: int
    gated: bool

    def binary_id(self, package: str) -> str:
        if self.kind == "lib":
            return package
        prefix = "bin/" if self.kind == "bin" else ""
        return f"{package}::{prefix}{self.binary}"


def rust_target(package: str, in_crate: PurePosixPath) -> tuple[str, str, str] | None:
    """(kind, binary, module path) of a crate's file: kind `lib`, `bin` or `test`.

    None for a file under a `tests/` subdirectory other than its `main.rs`, which
    any test binary may include.
    """
    parts = list(in_crate.with_suffix("").parts)
    if parts[0] == "tests":
        if (len(parts) == 2 and parts[1] != "mod") or parts[2:] == ["main"]:
            return ("test", parts[1], "")
        return None
    if parts[-1] == "mod":
        parts.pop()
    if parts[0] != "src":
        return None
    if parts[1:] == ["main"]:
        return ("bin", package, "")
    if parts[1] == "bin" and len(parts) > 2:
        rest = parts[3:] if parts[3:] != ["main"] else []
        return ("bin", parts[2], "::".join(rest))
    if parts[1:] == ["lib"]:
        return ("lib", package.replace("-", "_"), "")
    return ("lib", package.replace("-", "_"), "::".join(parts[1:]))


def _without_not(predicate: str) -> str:
    while match := NOT_CALL.search(predicate):
        end = closing(predicate, match.end() - 1)
        predicate = (
            predicate[: match.start()] + predicate[(end or len(predicate)) + 1 :]
        )
    return predicate


def _cfgs(masked: str, text: str, start: int, end: int) -> list[str]:
    """The predicates of every `cfg(…)`, `cfg!(…)` and `cfg_attr(…)` between start and end."""
    predicates = []
    for match in CFG_CALL.finditer(masked, start, end):
        close = closing(masked, match.end() - 1)
        predicates.append(text[match.end() : end if close is None else close])
    return predicates


def _names(feature: str) -> re.Pattern[str]:
    return re.compile(rf'\bfeature\s*=\s*"{re.escape(feature)}"')


def _gates(predicates: Iterable[str], feature: re.Pattern[str]) -> bool:
    """Some predicate needs the feature on: it names it outside a `not(…)`."""
    return any(feature.search(_without_not(p)) for p in predicates)


def _inline_modules(masked: str) -> list[tuple[int, int, re.Match[str]]]:
    spans = []
    for match in RUST_MOD.finditer(masked):
        if match.group("end") == "{":
            end = closing(masked, match.start("end"))
            spans.append((match.start(), len(masked) if end is None else end, match))
    return spans


def _module_path(*parts: str) -> str:
    return "::".join(part for part in parts if part)


def rust_gated_modules(
    package: str, in_crate: PurePosixPath, text: str, feature: str
) -> set[tuple[str, str, str]]:
    """(kind, binary, module path) of each module a file declares under a cfg on feature."""
    target = rust_target(package, in_crate)
    if target is None or feature not in text:
        return set()
    kind, binary, path = target
    masked = rust_mask(text)
    names = _names(feature)
    modules = _inline_modules(masked)
    gated = set()
    for match in RUST_MOD.finditer(masked):
        if not _gates(_cfgs(masked, text, *match.span("attrs")), names):
            continue
        chain = [
            m.group("name") for start, end, m in modules if start < match.start() < end
        ]
        gated.add((kind, binary, _module_path(path, *chain, match.group("name"))))
    return gated


def rust_tests(
    package: str, in_crate: PurePosixPath, text: str, feature: str
) -> list[RustTest]:
    """Each test function in a crate's file, gated when its file, an enclosing module or
    the function needs the feature on, or its body reads the feature in a cfg."""
    target = rust_target(package, in_crate)
    if target is None or "test" not in text:
        return []
    kind, binary, path = target
    masked = rust_mask(text)
    names = _names(feature)
    file_gated = any(
        _gates(_cfgs(masked, text, m.start(), len(masked))[:1], names)
        for m in INNER_CFG.finditer(masked)
    )
    modules = _inline_modules(masked)
    tests = []
    for match in RUST_FN.finditer(masked):
        attrs = match.span("attrs")
        if not TEST_ATTR.search(masked, *attrs):
            continue
        enclosing = [
            (start, m) for start, end, m in modules if start < match.start() < end
        ]
        body = masked.find("{", match.end())
        end = closing(masked, body) if body >= 0 else None
        gated = (
            file_gated
            or _gates(_cfgs(masked, text, *attrs), names)
            or any(
                _gates(_cfgs(masked, text, *m.span("attrs")), names)
                for _, m in enclosing
            )
            or any(
                names.search(p)
                for p in _cfgs(masked, text, body, len(masked) if end is None else end)
            )
        )
        chain = [m.group("name") for _, m in sorted(enclosing, key=lambda e: e[0])]
        tests.append(
            RustTest(
                kind,
                binary,
                _module_path(path, *chain, match.group("name")),
                line_of(masked, match.start("name")),
                gated,
            )
        )
    return tests


def nextest_filter(expression: str) -> Callable[[str, RustTest], bool]:
    """A predicate over (package, test) for a nextest filter of `|`-joined terms.

    Each term is `test(…)`, `binary(…)`, `binary_id(…)` or `package(…)` with a
    `/regex/`, `=exact` or `~contains` argument, or a bare one (contains for
    `test`, else exact). Anything else raises ValueError.
    """
    terms = []
    for raw in expression.split("|"):
        term = FILTER_TERM.fullmatch(raw.strip())
        if term is None:
            raise ValueError(
                f"{raw.strip()!r} is not a test(), binary(), binary_id() or package() "
                "term; the policy reads only those, joined by |"
            )
        predicate, arg = term.group("predicate"), term.group("arg")
        if len(arg) > 1 and arg[0] == arg[-1] == "/":
            try:
                re.compile(arg[1:-1])
            except re.error as err:
                raise ValueError(f"{raw.strip()!r}: {err}") from err
            terms.append((predicate, "regex", arg[1:-1]))
        elif arg.startswith("="):
            terms.append((predicate, "equal", arg[1:]))
        elif arg.startswith("~") or predicate == "test":
            terms.append((predicate, "contains", arg.removeprefix("~")))
        else:
            terms.append((predicate, "equal", arg))

    def selects(package: str, test: RustTest) -> bool:
        values = {
            "test": test.name,
            "binary": test.binary,
            "binary_id": test.binary_id(package),
            "package": package,
        }
        for predicate, how, arg in terms:
            value = values[predicate]
            if (
                (how == "regex" and re.search(arg, value))
                or (how == "equal" and value == arg)
                or (how == "contains" and arg in value)
            ):
                return True
        return False

    return selects


HARD = ("rust-layout", "rust-ignore-reason", "python-skip-reason", "rust-no-io")
RATCHETS = (
    "rust-sleeps",
    "python-sleeps",
    "rust-elapsed-assertions",
    "python-elapsed-assertions",
    "rust-port-helpers",
    "python-port-helpers",
)


def scan(
    crate_dirs: Iterable[str],
    files: Iterable[tuple[str, str]],
    no_io: Iterable[str] = (),
) -> dict[str, list[Hit]]:
    """Every rule's hits over (path, text) pairs, given the workspace crates' directories
    and the `[policy].no_io` paths."""
    dirs = sorted((d.rstrip("/") + "/" for d in crate_dirs), key=len, reverse=True)
    no_io = list(no_io)
    hits: dict[str, list[Hit]] = {rule: [] for rule in (*HARD, *RATCHETS)}
    for path, text in files:
        posix = PurePosixPath(path)
        if any(no_io_covers(entry, path) for entry in no_io):
            hits["rust-no-io"] += rust_io(path, text)
        if posix.suffix == ".rs":
            crate = next((d for d in dirs if path.startswith(d)), None)
            if crate is None:
                continue
            in_crate = PurePosixPath(path[len(crate) :])
            hits["rust-layout"] += rust_layout(path, in_crate, text)
            hits["rust-ignore-reason"] += rust_ignore_reasons(path, text)
            hits["rust-sleeps"] += rust_sleeps(path, in_crate, text)
            hits["rust-elapsed-assertions"] += rust_elapsed_assertions(
                path, in_crate, text
            )
            hits["rust-port-helpers"] += rust_port_helpers(path, in_crate, text)
        elif python_test_file(posix):
            hits["python-skip-reason"] += python_skip_reasons(path, text)
            hits["python-sleeps"] += python_sleeps(path, text)
            hits["python-elapsed-assertions"] += python_elapsed_assertions(path, text)
            hits["python-port-helpers"] += python_port_helpers(path, text)
    return {rule: sorted(found) for rule, found in hits.items()}
