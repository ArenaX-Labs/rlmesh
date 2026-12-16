use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use anyhow::anyhow;
use rlmesh::spaces::{Discrete, DiscreteOptions, Space};
use rlmesh::{Env, EnvServer, EnvServerOptions, InfoDict, Value};
use serde_json::json;

use super::{
    BootstrapSpec, CONTAINER_LOG_TAIL_LINES, ContainerState, OwnedContainer, OwnerPidLiveness,
    bounded_build_memory, builder_name, confirmed_terminal_summary, current_pid_namespace_id,
    docker_run_args, format_exit_report, format_startup_failure_report, is_docker_size, is_orphan,
    last_lines, owner_pid_liveness, parse_container_state, parse_owned_containers, pid_is_alive,
    render_bootstrap_json, render_dockerfile, resolve_build_memory, shell_quote, tail_text,
};
use crate::sandbox::source::{GymSourceRef, ResolvedEnvironmentSourceRef, ResolvedHfSourceRef};
use crate::sandbox::{
    EffectiveSandboxSpec, EnvironmentSourceRef, ResolvedRLMeshPackage, VectorizationMode,
};

fn pip_rlmesh_package() -> ResolvedRLMeshPackage {
    ResolvedRLMeshPackage::Pip {
        spec: "rlmesh==0.1.0b2".to_string(),
    }
}

fn gym_spec() -> EffectiveSandboxSpec {
    EffectiveSandboxSpec {
        schema_version: crate::sandbox::BOOTSTRAP_SCHEMA_VERSION,
        requested_source: EnvironmentSourceRef::parse("CartPole-v1").unwrap(),
        resolved_source: ResolvedEnvironmentSourceRef::Gym(GymSourceRef {
            env_id: "CartPole-v1".to_string(),
        }),
        base_image: "python:3.12-slim".to_string(),
        rlmesh_package: pip_rlmesh_package(),
        packages: vec![],
        imports: vec![],
        kwargs: BTreeMap::new(),
        num_envs: 1,
        vectorization_mode: VectorizationMode::Sync,
        build_memory: None,
        build_hash: "abcdef0123456789".to_string(),
    }
}

#[test]
fn dockerfile_installs_rlmesh_gymnasium_and_packages() {
    let spec = EffectiveSandboxSpec {
        packages: vec!["pygame".to_string()],
        ..gym_spec()
    };

    let dockerfile = render_dockerfile(&spec).unwrap();

    assert!(dockerfile.contains("FROM python:3.12-slim"));
    assert!(dockerfile.contains("rlmesh==0.1.0b2"));
    assert!(dockerfile.contains("gymnasium"));
    assert!(dockerfile.contains("pygame"));
    assert!(dockerfile.contains("rlmesh._bootstrap.sandbox_env"));
    assert!(dockerfile.contains("ENV RLMESH_READY_FILE=/tmp/rlmesh-ready.json"));
    assert!(dockerfile.contains("HEALTHCHECK"));
    assert!(!dockerfile.contains("COPY source"));
    assert!(!dockerfile.contains("COPY bootstrap.json"));
    assert!(!dockerfile.contains("bootstrap.json"));
}

#[test]
fn build_memory_resolution_ceiling_and_builder_name() {
    const GIB: u64 = 1024 * 1024 * 1024;
    assert_eq!(bounded_build_memory(32 * GIB), 24 * GIB);
    assert_eq!(bounded_build_memory(8 * GIB), 4 * GIB);
    assert_eq!(bounded_build_memory(0), 4 * GIB);

    assert_eq!(resolve_build_memory("off").unwrap(), None);
    assert_eq!(resolve_build_memory("").unwrap(), None);
    assert_eq!(resolve_build_memory("20g").unwrap().as_deref(), Some("20g"));
    assert!(
        resolve_build_memory("auto")
            .unwrap()
            .is_some_and(|m| m.parse::<u64>().is_ok())
    );
    for bad in ["garbage", ";;;", "20 g", "-5g", "0"] {
        assert!(
            resolve_build_memory(bad).is_err(),
            "{bad} should be rejected"
        );
    }

    assert!(
        ["20g", "2048m", "1.5g", "1073741824", "512k", "1t"]
            .iter()
            .all(|s| is_docker_size(s))
    );
    assert!(
        !["", "g", "0", "-5g", "garbage", "20 g", "b"]
            .iter()
            .any(|s| is_docker_size(s))
    );

    assert_eq!(builder_name("20g"), "rlmesh-build-20g");
    assert_eq!(builder_name("25769803776"), "rlmesh-build-25769803776");
}

#[test]
fn docker_run_args_are_the_whole_hardened_command() {
    let pid_namespace = current_pid_namespace_id();
    if cfg!(target_os = "linux") {
        assert!(pid_namespace.is_some(), "Linux exposes /proc/self/ns/pid");
    }
    for bootstrap in ["{}", "{\"spec\":{\"kind\":\"gym\"}}"] {
        let mut expected: Vec<String> = [
            "run",
            "-d",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--label",
            "rlmesh.sandbox=1",
            "--label",
            "rlmesh.sandbox.owner-pid=4242",
        ]
        .map(str::to_owned)
        .to_vec();
        if let Some(pid_namespace) = &pid_namespace {
            expected.extend([
                "--label".to_owned(),
                format!("rlmesh.sandbox.owner-pid-ns={pid_namespace}"),
            ]);
        }
        expected.extend([
            "--env".to_owned(),
            format!("RLMESH_BOOTSTRAP_JSON={bootstrap}"),
            "--env".to_owned(),
            "RLMESH_ADDRESS=0.0.0.0:40000".to_owned(),
            "--env".to_owned(),
            "RLMESH_NAME=env".to_owned(),
            "--env".to_owned(),
            "RLMESH_HOST_IDENTITY".to_owned(),
            "--name".to_owned(),
            "rlmesh-sandbox-test".to_owned(),
            "-p".to_owned(),
            "127.0.0.1:40000:40000".to_owned(),
            "sha256:abc".to_owned(),
        ]);
        assert_eq!(
            docker_run_args("rlmesh-sandbox-test", "sha256:abc", bootstrap, 4242, 40000),
            expected
        );
    }
}

#[test]
fn render_bootstrap_json_carries_runtime_params() {
    let mut kwargs = BTreeMap::new();
    kwargs.insert("render_mode".to_string(), json!("rgb_array"));
    let spec = EffectiveSandboxSpec {
        kwargs,
        num_envs: 4,
        vectorization_mode: VectorizationMode::Async,
        ..gym_spec()
    };

    let json = render_bootstrap_json(&spec).unwrap();
    assert!(json.contains("rgb_array"));
    assert!(json.contains("\"num_envs\":4"));
    assert!(json.contains("async"));
}

#[test]
fn transient_inspect_failure_does_not_confirm_termination() {
    let running = ContainerState {
        status: "running".to_string(),
        exit_code: None,
        error: String::new(),
    };
    let exited = ContainerState {
        status: "exited".to_string(),
        exit_code: Some(0),
        error: String::new(),
    };

    assert!(confirmed_terminal_summary(Ok(Some(exited))).is_some());
    assert!(confirmed_terminal_summary(Ok(Some(running))).is_none());
    assert!(confirmed_terminal_summary(Ok(None)).is_none());
    assert!(
        confirmed_terminal_summary(Err(anyhow!("docker inspect failed: daemon busy"))).is_none()
    );
}

#[test]
fn parse_owned_containers_reads_id_pid_and_status() {
    let parsed = parse_owned_containers(
        "abc123|4242|pid:[4026531836]|running\ndef456|7|pid:[4026531837]|exited\n",
    );
    assert_eq!(
        parsed,
        vec![
            OwnedContainer {
                id: "abc123".to_string(),
                owner_pid: Some(4242),
                owner_pid_namespace: Some("pid:[4026531836]".to_string()),
                status: "running".to_string(),
            },
            OwnedContainer {
                id: "def456".to_string(),
                owner_pid: Some(7),
                owner_pid_namespace: Some("pid:[4026531837]".to_string()),
                status: "exited".to_string(),
            },
        ]
    );
}

#[test]
fn parse_owned_containers_handles_legacy_unlabeled_pid() {
    let parsed = parse_owned_containers("abc123|||running\nxyz789|notapid||exited\n");
    assert_eq!(
        parsed,
        vec![
            OwnedContainer {
                id: "abc123".to_string(),
                owner_pid: None,
                owner_pid_namespace: None,
                status: "running".to_string(),
            },
            OwnedContainer {
                id: "xyz789".to_string(),
                owner_pid: None,
                owner_pid_namespace: None,
                status: "exited".to_string(),
            },
        ]
    );
    assert!(parse_owned_containers("\n  \n").is_empty());
    assert!(parse_owned_containers("").is_empty());
}

#[test]
fn is_orphan_truth_table() {
    use OwnerPidLiveness::{Alive, Dead, Unknown};
    for (status, owner_pid, liveness, orphan) in [
        ("running", Some(4242), Alive, false),
        ("exited", Some(4242), Alive, false),
        ("running", Some(4242), Dead, true),
        ("exited", Some(4242), Dead, true),
        ("running", Some(4242), Unknown, false),
        ("exited", Some(4242), Unknown, false),
        ("exited", None, Unknown, true),
        ("dead", None, Unknown, true),
        ("created", None, Unknown, true),
        ("running", None, Unknown, false),
        ("Running", None, Unknown, false),
    ] {
        assert_eq!(
            is_orphan(status, owner_pid, liveness),
            orphan,
            "{status} owned by {owner_pid:?} ({liveness:?})"
        );
    }
}

#[test]
fn owner_pid_liveness_is_unknown_without_matching_namespace() {
    assert_eq!(
        owner_pid_liveness(4242, None, Some("pid:[1]")),
        OwnerPidLiveness::Unknown
    );
    assert_eq!(
        owner_pid_liveness(4242, Some("pid:[2]"), Some("pid:[1]")),
        OwnerPidLiveness::Unknown
    );
    assert_eq!(
        owner_pid_liveness(4242, Some("pid:[1]"), None),
        OwnerPidLiveness::Unknown
    );
}

#[test]
fn pid_is_alive_detects_current_process() {
    assert!(pid_is_alive(std::process::id()));
    assert!(!pid_is_alive(u32::MAX));
}

#[test]
fn container_state_parses_exit_details() {
    let state = parse_container_state("exited\n2\nboom\n").unwrap();

    assert_eq!(
        state,
        ContainerState {
            status: "exited".to_string(),
            exit_code: Some(2),
            error: "boom".to_string(),
        }
    );
    assert!(state.is_terminal());
    assert_eq!(
        state.summary(),
        "container state: status=exited, exit_code=2, error=boom"
    );
}

#[test]
fn startup_failure_report_includes_container_context() {
    let message = format_startup_failure_report(
        "abc123",
        "rlmesh-sandbox-test",
        "connection refused",
        "container state: status=exited, exit_code=1",
        "container logs:\ntraceback",
        None,
    );

    assert!(message.contains("connection refused"));
    assert!(message.contains("container id: abc123"));
    assert!(message.contains("container name: rlmesh-sandbox-test"));
    assert!(message.contains("exit_code=1"));
    assert!(message.contains("traceback"));
}

#[test]
fn startup_failure_report_appends_skew_hint() {
    let with_hint = format_startup_failure_report(
        "abc123",
        "rlmesh-sandbox-test",
        "handshake failed",
        "container state: status=exited, exit_code=2",
        "container logs:\nusage: ...",
        Some("pass rlmesh_package=\"local\""),
    );
    assert!(with_hint.contains("hint: pass rlmesh_package=\"local\""));
}

#[test]
fn an_exited_container_leads_its_report_with_its_exit() {
    let state = parse_container_state("exited\n1\n\n").unwrap();
    let logs: String = (1..=60).map(|i| format!("line {i}\n")).collect();
    let report = format_exit_report(
        &state,
        "abc123",
        "rlmesh-sandbox-test",
        &last_lines(&logs, CONTAINER_LOG_TAIL_LINES),
        None,
    );
    assert!(
        report.starts_with(
            "the env container exited with code 1 during startup; its last log lines:\nline 21\n"
        ),
        "{report}"
    );
    assert!(
        report.contains("line 60\ncontainer id: abc123\n"),
        "{report}"
    );
    assert!(!report.contains("line 20\n"), "{report}");
    assert!(!report.contains("timed out"), "{report}");
}

#[test]
fn tail_text_keeps_log_tail() {
    let value = "alpha\nbeta\ngamma";

    assert_eq!(tail_text(value, value.len()), value);
    let tail = tail_text(value, 10);
    assert!(tail.starts_with("[truncated to last 10 bytes]"));
    assert!(tail.ends_with("eta\ngamma"));
    assert!(!tail.ends_with("alpha"));
}

#[test]
fn dockerfile_copies_hf_source_and_installs_requirements() {
    let spec = EffectiveSandboxSpec {
        schema_version: crate::sandbox::BOOTSTRAP_SCHEMA_VERSION,
        requested_source: EnvironmentSourceRef::parse("hf://org/repo@main:suite").unwrap(),
        resolved_source: ResolvedEnvironmentSourceRef::Hf(ResolvedHfSourceRef {
            repo: "org/repo".to_string(),
            resolved_revision: "0123456789abcdef0123456789abcdef01234567".to_string(),
            suite: Some("suite".to_string()),
            task: None,
        }),
        base_image: "python:3.12-slim".to_string(),
        rlmesh_package: pip_rlmesh_package(),
        packages: vec!["numpy==2.0.0".to_string()],
        imports: vec![],
        kwargs: BTreeMap::new(),
        num_envs: 1,
        vectorization_mode: VectorizationMode::Sync,
        build_memory: None,
        build_hash: "abcdef0123456789".to_string(),
    };

    let dockerfile = render_dockerfile(&spec).unwrap();

    assert!(dockerfile.contains("COPY source /opt/rlmesh/source"));
    assert!(dockerfile.contains("/opt/rlmesh/source/requirements.txt"));
    assert!(dockerfile.contains("numpy==2.0.0"));
}

#[test]
fn dockerfile_copies_and_installs_rlmesh_wheel_package() {
    let spec = EffectiveSandboxSpec {
        rlmesh_package: ResolvedRLMeshPackage::Wheel {
            source_path: "/tmp/rlmesh-0.1.0b2-cp311-abi3-manylinux_x86_64.whl".into(),
            install_path: "/opt/rlmesh/packages/rlmesh-0.1.0b2-cp311-abi3-manylinux_x86_64.whl"
                .to_string(),
            sha256: "abc".to_string(),
        },
        ..gym_spec()
    };

    let dockerfile = render_dockerfile(&spec).unwrap();

    assert!(dockerfile.contains("COPY packages /opt/rlmesh/packages"));
    assert!(
        dockerfile.contains("/opt/rlmesh/packages/rlmesh-0.1.0b2-cp311-abi3-manylinux_x86_64.whl")
    );
}

#[test]
fn hf_bootstrap_spec_includes_suite_and_task() {
    let spec = EffectiveSandboxSpec {
        schema_version: crate::sandbox::BOOTSTRAP_SCHEMA_VERSION,
        requested_source: EnvironmentSourceRef::parse("hf://org/repo@main:suite/0").unwrap(),
        resolved_source: ResolvedEnvironmentSourceRef::Hf(ResolvedHfSourceRef {
            repo: "org/repo".to_string(),
            resolved_revision: "0123456789abcdef0123456789abcdef01234567".to_string(),
            suite: Some("suite".to_string()),
            task: Some("0".to_string()),
        }),
        base_image: "python:3.12-slim".to_string(),
        rlmesh_package: pip_rlmesh_package(),
        packages: vec![],
        imports: vec![],
        kwargs: BTreeMap::new(),
        num_envs: 1,
        vectorization_mode: VectorizationMode::Sync,
        build_memory: None,
        build_hash: "abcdef0123456789".to_string(),
    };

    let BootstrapSpec::Hf(bootstrap) = BootstrapSpec::from_effective_spec(&spec).unwrap() else {
        panic!("expected HF bootstrap spec");
    };

    assert_eq!(bootstrap.suite.as_deref(), Some("suite"));
    assert_eq!(bootstrap.task.as_deref(), Some("0"));
}

#[test]
fn shell_quote_handles_single_quotes() {
    assert_eq!(shell_quote("pkg=='x'"), "'pkg=='\"'\"'x'\"'\"''");
}

struct Still;

impl Env for Still {
    fn observation_space(&self) -> Space {
        Discrete::new(2, DiscreteOptions::default()).unwrap().into()
    }
    fn action_space(&self) -> Space {
        Discrete::new(2, DiscreteOptions::default()).unwrap().into()
    }
    fn reset(
        &mut self,
        _seed: Option<i64>,
        _options: Option<&InfoDict>,
    ) -> rlmesh::Result<(Value, InfoDict)> {
        Ok((Value::Int(0), InfoDict::new()))
    }
    fn step(
        &mut self,
        _action: Option<Value>,
    ) -> rlmesh::Result<(Value, f64, bool, bool, InfoDict)> {
        Ok((Value::Int(0), 0.0, true, false, InfoDict::new()))
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_readiness_wait_stops_at_a_refused_key() {
    let server = EnvServer::new(
        Still,
        EnvServerOptions {
            address: Some(":0/env".into()),
            ..Default::default()
        },
    )
    .unwrap();
    server.start().unwrap();
    let address = server.address().to_string();
    let (_, other) = rlmesh_session::address::launch_identity().unwrap();
    let (base, rest) = address.split_once('#').expect("a keyed address");
    let name = rest.split_once('/').map_or("env", |(_, name)| name);
    let wrong = format!("{base}#{other}/{name}");
    let started = Instant::now();
    let err = super::wait_for_ready(&wrong, "rlmesh-no-such-container", Duration::from_secs(30))
        .await
        .expect_err("refused");
    assert!(
        started.elapsed() < Duration::from_secs(10),
        "waited {:?}: {err}",
        started.elapsed()
    );
    drop(server);
}
