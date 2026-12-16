from __future__ import annotations

from pathlib import PurePosixPath

import pytest

from tools.policy import check_rlmesh_policy as policy

hygiene = policy.hygiene
Hit = hygiene.Hit
SRC = PurePosixPath("src/join.rs")
TESTS = PurePosixPath("tests/flow.rs")


def lines(hits: list[Hit]) -> list[str]:
    return [f"{hit.path}:{hit.line}" for hit in hits]


def inline_tests(body_lines: int) -> str:
    body = "    #[test]\n    fn it() {}\n" + "    // line\n" * (body_lines - 4)
    return f"fn real() {{}}\n\n#[cfg(test)]\nmod tests {{\n{body}}}\n"


def test_one_tests_module_under_the_limit_passes() -> None:
    assert hygiene.rust_layout("j.rs", SRC, inline_tests(199)) == []
    assert hygiene.rust_layout("j.rs", SRC, "#[cfg(test)]\nmod tests;\n") == []
    assert (
        hygiene.rust_layout(
            "j.rs",
            SRC,
            "#[cfg(test)]\nmod tests;\n#[cfg(test)]\npub(crate) mod testing {}\n",
        )
        == []
    )


def test_an_inline_tests_module_of_200_lines_fails() -> None:
    (hit,) = hygiene.rust_layout("crates/a/src/join.rs", SRC, inline_tests(200))
    assert str(hit) == (
        "crates/a/src/join.rs:4: inline `tests` module of 200 lines (it must be under "
        "200): move it to `join/tests.rs`"
    )


def test_a_second_test_module_fails() -> None:
    text = '#[cfg(test)]\nmod tests;\n\n#[cfg(all(test, feature = "std"))]\n#[allow(dead_code)]\npub(crate) mod helpers {\n}\n'
    (hit,) = hygiene.rust_layout("crates/a/src/join.rs", SRC, text)
    assert str(hit).startswith("crates/a/src/join.rs:6: a second test module `helpers`")
    twice = "#[cfg(test)]\nmod tests {}\n#[cfg(test)]\nmod tests_two {}\n"
    assert lines(hygiene.rust_layout("j.rs", SRC, twice)) == ["j.rs:4"]


def test_layout_reads_code_not_comments_strings_or_other_cfgs() -> None:
    text = (
        '// #[cfg(test)]\n// mod other;\nconst S: &str = "#[cfg(test)] mod x {}";\n'
        '#[cfg(not(test))]\nmod real;\n#[cfg(feature = "testing")]\nmod featured;\n'
    )
    assert hygiene.rust_layout("j.rs", SRC, text) == []


def test_a_tests_suffixed_file_fails() -> None:
    (hit,) = hygiene.rust_layout(
        "crates/a/src/model/engine/fused_route_tests.rs",
        PurePosixPath("src/model/engine/fused_route_tests.rs"),
        "",
    )
    assert hit.line == 1 and "`fused_route/tests.rs`" in hit.what
    assert (
        hygiene.rust_layout("t.rs", PurePosixPath("src/join/tests.rs"), "mod x;") == []
    )
    assert hygiene.rust_layout("t.rs", TESTS, inline_tests(400)) == []


def test_every_ignore_carries_a_reason() -> None:
    text = (
        '#[test]\n#[ignore = "slow: mise run test:rust:slow"]\nfn a() {}\n'
        "#[test]\n#[ignore]\nfn b() {}\n"
        '#[test]\n#[ignore = ""]\nfn c() {}\n'
        "#[cfg_attr(miri, ignore)]\nfn d() {}\n"
        "// #[ignore]\n"
    )
    assert lines(hygiene.rust_ignore_reasons("x.rs", text)) == [
        "x.rs:5",
        "x.rs:8",
        "x.rs:10",
    ]


def test_every_pytest_skip_carries_a_reason() -> None:
    text = """import pytest
from pytest import mark

np = pytest.importorskip("numpy")

@pytest.mark.skip
def test_a(): ...

@pytest.mark.skip(reason="flaky upstream")
def test_b(): ...

@pytest.mark.skipif(sys.platform == "win32")
def test_c(): ...

@mark.skipif(True, reason="no")
def test_d(): ...

def test_e():
    pytest.skip()
    pytest.skip("no daemon")
    pytest.skip(reason="")
"""
    assert lines(hygiene.python_skip_reasons("t.py", text)) == [
        "t.py:6",
        "t.py:12",
        "t.py:19",
        "t.py:21",
    ]


RUST_SLEEPS = """use std::time::Duration;
use tokio::time::sleep;

fn production() { std::thread::sleep(Duration::ZERO); }

#[cfg(test)]
mod tests {
    #[test]
    fn a() {
        std::thread::sleep(D);
        // thread::sleep(D);
        let s = "tokio::time::sleep(D)";
    }
    #[tokio::test]
    async fn b() {
        tokio::time::sleep(D).await;
        sleep(D).await;
    }
    async fn sleep_less() {}
}
"""


def test_rust_sleeps_count_in_test_code_only() -> None:
    assert lines(hygiene.rust_sleeps("j.rs", SRC, RUST_SLEEPS)) == [
        "j.rs:10",
        "j.rs:16",
        "j.rs:17",
    ]
    assert lines(hygiene.rust_sleeps("t.rs", TESTS, "fn f() { thread::sleep(D) }")) == [
        "t.rs:1"
    ]
    assert hygiene.rust_sleeps("j.rs", SRC, "fn f() { sleep(D) }") == []


def test_python_sleeps_count_calls() -> None:
    text = """import asyncio
import time
from time import sleep

def test_a():
    time.sleep(0.1)
    sleep(1)
    # time.sleep(1)
    note = "asyncio.sleep(1)"

async def test_b():
    await asyncio.sleep(0)
"""
    assert lines(hygiene.python_sleeps("t.py", text)) == ["t.py:6", "t.py:7", "t.py:12"]
    assert hygiene.python_sleeps("t.py", "def f():\n    sleep(1)\n") == []


RUST_ELAPSED = """#[test]
fn a() {
    let started = Instant::now();
    work();
    let took = started.elapsed();
    assert!(took < Duration::from_secs(2), "{took:?}");
    assert!(started.elapsed() < LIMIT);
    assert_eq!(count, 3);
}

#[test]
#[ignore = "timing, not correctness: run with --release"]
fn b() {
    assert!(Instant::now().duration_since(t) < LIMIT);
}
"""


def test_rust_elapsed_assertions_outside_ignored_tests() -> None:
    assert lines(hygiene.rust_elapsed_assertions("t.rs", TESTS, RUST_ELAPSED)) == [
        "t.rs:6",
        "t.rs:7",
    ]
    assert hygiene.rust_elapsed_assertions("j.rs", SRC, RUST_ELAPSED) == []


def test_python_elapsed_assertions_outside_perf() -> None:
    text = """import time
import pytest

def test_a():
    start = time.monotonic()
    work()
    took = time.monotonic() - start
    assert took < 2
    assert time.perf_counter() - start < 1
    assert result.elapsed_s < 3
    assert count == 3

@pytest.mark.perf
def test_b():
    start = time.monotonic()
    assert time.monotonic() - start < 1
"""
    assert lines(hygiene.python_elapsed_assertions("t.py", text)) == [
        "t.py:8",
        "t.py:9",
        "t.py:10",
    ]
    whole = (
        "import pytest\npytestmark = pytest.mark.perf\nassert time.monotonic() < 1\n"
    )
    assert hygiene.python_elapsed_assertions("t.py", whole) == []


RUST_PORTS = """fn free_port() -> u16 {
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
    listener.local_addr().unwrap().port()
}

fn chained() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

fn served() -> u16 {
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || for _ in listener.incoming() {});
    port
}

fn reserved() -> (u16, TcpSocket) {
    let socket = TcpSocket::new_v4().unwrap();
    socket.bind(([127, 0, 0, 1], 0).into()).unwrap();
    (socket.local_addr().unwrap().port(), socket)
}
"""


def test_rust_port_helpers_that_drop_the_socket() -> None:
    hits = hygiene.rust_port_helpers("t.rs", TESTS, RUST_PORTS)
    assert [str(hit) for hit in hits] == [
        "t.rs:1: `free_port` returns a port it no longer holds",
        "t.rs:6: `chained` returns a port it no longer holds",
    ]
    assert hygiene.rust_port_helpers("j.rs", SRC, RUST_PORTS) == []


def test_python_port_helpers_that_drop_the_socket() -> None:
    text = """import socket

def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]

@pytest.fixture
def session_port() -> int:
    with socket.socket() as tcp:
        tcp.bind(("127.0.0.1", 0))
        port = int(tcp.getsockname()[1])
    yield port

@pytest.fixture
def server():
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    yield listener.getsockname()[1]
"""
    assert lines(hygiene.python_port_helpers("t.py", text)) == ["t.py:3", "t.py:9"]


def test_scan_sorts_files_into_rust_crates_and_python_tests() -> None:
    hits = hygiene.scan(
        ["crates/a", "crates/a/inner"],
        [
            ("crates/a/tests/flow.rs", "fn f() { thread::sleep(D) }"),
            (
                "crates/a/inner/src/lib.rs",
                "#[cfg(test)]\nmod tests { fn f() { thread::sleep(D) } }",
            ),
            ("tools/build.rs", "fn f() { thread::sleep(D) }"),
            ("python/tests/test_x.py", "import time\ntime.sleep(1)\n"),
            ("python/src/x.py", "import time\ntime.sleep(1)\n"),
        ],
    )
    assert lines(hits["rust-sleeps"]) == [
        "crates/a/inner/src/lib.rs:2",
        "crates/a/tests/flow.rs:1",
    ]
    assert lines(hits["python-sleeps"]) == ["python/tests/test_x.py:2"]


@pytest.mark.parametrize(
    ("code", "what", "line"),
    [
        ("use tokio::sync::mpsc;", "tokio", 1),
        ("#[tokio::test]\nfn t() {}", "tokio", 1),
        ("let s = zenoh::open(c);", "zenoh", 1),
        ("use zenoh_ext::Flag;", "zenoh_ext", 1),
        ("extern crate socket2;", "socket2", 1),
        ("let _ = std::time::Instant::now();", "Instant", 1),
        ("use std::time::{Duration, Instant};", "Instant", 1),
        ("let _ = Instant::now();", "Instant", 1),
        ("let _ = SystemTime::now();", "SystemTime", 1),
        ("let _ = std::time::UNIX_EPOCH;", "UNIX_EPOCH", 1),
        ("std::thread::spawn(f);", "std::thread", 1),
        ("use std::thread;", "std::thread", 1),
        ("thread::sleep(D);", "std::thread", 1),
        ("use std::{collections::HashMap,\n    thread};", "std::thread", 2),
        ("let s = std::net::UdpSocket::bind(a);", "std::net", 1),
        ("let t = std::fs::read(p);", "std::fs", 1),
        ("std::process::exit(1);", "std::process", 1),
        ('let v = std::env::var("X");', "std::env", 1),
        ("async fn run() {}", "async", 1),
        ("let f = async move { 1 };", "async", 1),
        ("rx.recv()\n    .await;", ".await", 2),
    ],
)
def test_rust_io_flags_clocks_threads_async_and_io(
    code: str, what: str, line: int
) -> None:
    (hit,) = hygiene.rust_io("s.rs", code)
    assert str(hit) == (
        f"s.rs:{line}: "
        f"`{what}` in no-IO code: take the time as `now_ns`, return an `Output` for "
        "the IO half to perform"
    )


@pytest.mark.parametrize(
    "code",
    [
        "// let _ = std::time::Instant::now();",
        "/* tokio::spawn(f) */",
        "/// never awaits, sends, spawns or reads a clock: `Instant`\nfn f() {}",
        'let s = "std::thread::spawn(f).await";',
        'let s = r#"zenoh::open(c)"#;',
        "use core::time::Duration;\nuse std::time::Duration as D;",
        "use std::collections::{BTreeMap, HashMap, HashSet};",
        "use std::sync::{Arc, Mutex, RwLock};",
        "use std::io::Write;\nfn w() -> std::io::Result<()> { Ok(()) }",
        "thread_local! { static X: u8 = 0; }",
        "use crate::host::thread::Pool;",
        "let instant_ns = now_ns; let threads = 1; let asynchronous = true;",
    ],
)
def test_rust_io_reads_code_and_allows_pure_std(code: str) -> None:
    assert hygiene.rust_io("s.rs", code) == []


def test_scan_checks_no_io_rules_only_in_the_listed_paths() -> None:
    probe = "fn f() { let _ = std::time::Instant::now(); }\n"
    hits = hygiene.scan(
        ["crates/s"],
        [
            ("crates/s/src/host/state.rs", probe),
            ("crates/s/src/host/state/tests/a.rs", probe),
            ("crates/s/src/host/stateful.rs", probe),
            ("crates/s/src/host/io.rs", probe),
        ],
        ["crates/s/src/host/state.rs", "crates/s/src/host/state/"],
    )
    assert lines(hits["rust-no-io"]) == [
        "crates/s/src/host/state.rs:1",
        "crates/s/src/host/state/tests/a.rs:1",
    ]
    assert not hygiene.no_io_covers("crates/s/src/host/state", "crates/s/README.md")


def test_rust_target_names_the_binary_and_module_of_a_file() -> None:
    def target(path: str) -> tuple[str, str, str] | None:
        return hygiene.rust_target("a-b", PurePosixPath(path))

    assert target("src/lib.rs") == ("lib", "a_b", "")
    assert target("src/x/y.rs") == ("lib", "a_b", "x::y")
    assert target("src/x/mod.rs") == ("lib", "a_b", "x")
    assert target("src/main.rs") == ("bin", "a-b", "")
    assert target("src/bin/d.rs") == ("bin", "d", "")
    assert target("src/bin/d/main.rs") == ("bin", "d", "")
    assert target("tests/flow.rs") == ("test", "flow", "")
    assert target("tests/flow/main.rs") == ("test", "flow", "")
    assert target("tests/support/mod.rs") is None
    assert target("benches/b.rs") is None


GATED = """\
#[cfg(feature = "gw")]
mod relay;
#[cfg(not(feature = "gw"))]
mod plain;

#[cfg(test)]
mod tests {
    #[test]
    fn plain() { let s = "feature = \\"gw\\""; }

    #[tokio::test(flavor = "multi_thread")]
    async fn reads_it() {
        if cfg!(feature = "gw") {}
    }

    #[test]
    #[cfg(all(unix, feature = "gw"))]
    fn only_with_it() {}

    #[test]
    #[cfg(not(feature = "gw"))]
    fn only_without_it() {}

    #[cfg(feature = "gw")]
    mod inner {
        #[test]
        fn nested() {}
    }

    fn helper() {}
}
"""


def test_rust_tests_reads_each_tests_name_and_gate() -> None:
    tests = hygiene.rust_tests("a", PurePosixPath("src/x.rs"), GATED, "gw")
    assert [(t.name, t.line, t.gated) for t in tests] == [
        ("x::tests::plain", 9, False),
        ("x::tests::reads_it", 12, True),
        ("x::tests::only_with_it", 18, True),
        ("x::tests::only_without_it", 22, False),
        ("x::tests::inner::nested", 27, True),
    ]
    assert {t.kind for t in tests} == {"lib"}
    assert [t.gated for t in hygiene.rust_tests("a", SRC, GATED, "other")] == [
        False
    ] * 5


def test_a_file_gated_whole_gates_every_test() -> None:
    text = '#![cfg(feature = "gw")]\n\n#[test]\nfn a() {}\n'
    (test,) = hygiene.rust_tests("a", TESTS, text, "gw")
    assert (test.binary, test.name, test.gated) == ("flow", "a", True)
    assert test.binary_id("a") == "a::flow"


def test_rust_gated_modules_are_the_ones_a_cfg_on_the_feature_declares() -> None:
    assert hygiene.rust_gated_modules("a", PurePosixPath("src/x.rs"), GATED, "gw") == {
        ("lib", "a", "x::relay"),
        ("lib", "a", "x::tests::inner"),
    }


def test_a_nextest_filter_selects_by_test_binary_and_package() -> None:
    selects = hygiene.nextest_filter(
        "test(/gw/) | binary_id(a::flow) | binary(=d) | package(~other)"
    )

    def test(kind: str, binary: str, name: str) -> hygiene.RustTest:
        return hygiene.RustTest(kind, binary, name, 1, True)

    assert selects("a", test("lib", "a", "gw::tests::t"))
    assert selects("a", test("test", "flow", "t"))
    assert selects("a", test("bin", "d", "t"))
    assert selects("another", test("lib", "another", "t"))
    assert not selects("a", test("lib", "a", "tests::t"))
    assert not selects("a", test("test", "flower", "t"))
    assert hygiene.nextest_filter("test(gw)")("a", test("lib", "a", "x_gw"))


@pytest.mark.parametrize(
    "expression", ["test(/gw/) & binary(x)", "not test(gw)", "kind(lib)", "test(/(/)"]
)
def test_a_nextest_filter_the_policy_cannot_read_is_refused(expression: str) -> None:
    with pytest.raises(ValueError):
        hygiene.nextest_filter(expression)
