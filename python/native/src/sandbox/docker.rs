use std::fs;
use std::process::Command;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use rlmesh_session::address::{HOST_IDENTITY_VAR, launch_identity};
use serde::Serialize;
use tempfile::TempDir;
use uuid::Uuid;

use crate::sandbox::source::ResolvedEnvironmentSourceRef;
use crate::sandbox::{EffectiveSandboxSpec, EnvironmentSourceRef, hf, shell_quote};

const ENV_NAME: &str = "env";
const READY_PROBE_TIMEOUT: Duration = Duration::from_secs(2);
const CONTAINER_LOG_TAIL_BYTES: usize = 64 * 1024;
const CONTAINER_LOG_TAIL_LINES: usize = 40;

const OWNER_LABEL: &str = "rlmesh.sandbox=1";
const OWNER_LABEL_FILTER: &str = "label=rlmesh.sandbox=1";

const OWNER_PID_LABEL_KEY: &str = "rlmesh.sandbox.owner-pid";
const OWNER_PID_NS_LABEL_KEY: &str = "rlmesh.sandbox.owner-pid-ns";

const REAP_PS_FORMAT: &str = "{{.ID}}|{{.Label \"rlmesh.sandbox.owner-pid\"}}|{{.Label \"rlmesh.sandbox.owner-pid-ns\"}}|{{.State}}";

#[derive(Debug, Clone)]
pub struct BuildArtifact {
    pub image_id: String,
}

#[derive(Clone)]
pub struct StartedContainer {
    pub container_id: String,
    pub address: String,
}

impl std::fmt::Debug for StartedContainer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StartedContainer")
            .field("container_id", &self.container_id)
            .field("address", &rlmesh_session::address::redact(&self.address))
            .finish()
    }
}

pub fn ensure_image(spec: &EffectiveSandboxSpec) -> Result<BuildArtifact> {
    ensure_image_tagged(spec, &spec.image_tag())
}

fn ensure_image_tagged(spec: &EffectiveSandboxSpec, image_tag: &str) -> Result<BuildArtifact> {
    if let Some(image_id) = inspect_image_id(image_tag)? {
        return Ok(BuildArtifact { image_id });
    }

    let tempdir = tempfile::tempdir().context("failed to create sandbox build context")?;
    write_build_context(spec, &tempdir)?;

    let build_memory = match spec.build_memory.as_deref() {
        Some(raw) => resolve_build_memory(raw)?,
        None => None,
    };
    let output = match &build_memory {
        Some(memory) => {
            let builder = ensure_bounded_builder(memory)?;
            Command::new("docker")
                .args([
                    "buildx",
                    "build",
                    "--builder",
                    &builder,
                    "--load",
                    "-t",
                    image_tag,
                    ".",
                ])
                .current_dir(tempdir.path())
                .output()
                .context("failed to invoke docker buildx build")?
        }
        None => Command::new("docker")
            .args(["build", "-t", image_tag, "."])
            .current_dir(tempdir.path())
            .output()
            .context("failed to invoke docker build")?,
    };
    if !output.status.success() {
        bail!("docker build failed:\n{}", command_output(&output));
    }

    let image_id = inspect_image_id(image_tag)?
        .ok_or_else(|| anyhow!("docker build completed but image id was not found"))?;
    Ok(BuildArtifact { image_id })
}

pub async fn run_container_async(
    spec: &EffectiveSandboxSpec,
    artifact: &BuildArtifact,
) -> Result<StartedContainer> {
    let container_name = format!("rlmesh-sandbox-{}-{}", spec.slug(), Uuid::new_v4().simple());
    let bootstrap_json = render_bootstrap_json(spec)?;
    let host_port = free_session_port()?;
    // The value rides docker's environment, never its argv.
    let (identity, key) = launch_identity()?;
    let output = out_of_ctrl_c_reach(&mut Command::new("docker"))
        .env(HOST_IDENTITY_VAR, identity.as_str())
        .args(docker_run_args(
            &container_name,
            &artifact.image_id,
            &bootstrap_json,
            std::process::id(),
            host_port,
        ))
        .output()
        .context("failed to start docker container")?;
    if !output.status.success() {
        let _ = discard_container(&container_name);
        bail!("docker run failed:\n{}", command_output(&output));
    }

    let container_id = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let address = format!("127.0.0.1:{host_port}#{key}/{ENV_NAME}");
    if let Err(err) = wait_for_ready(&address, &container_id, Duration::from_secs(30)).await {
        let hint = spec.rlmesh_package.skew_hint();
        let report = startup_failure_report(&container_id, &container_name, &err, hint.as_deref());
        // Kill, not stop: the entrypoint (PID 1) ignores SIGTERM, so stop would wait out its grace period.
        let _ = discard_container(&container_id);
        return Err(report);
    }

    Ok(StartedContainer {
        container_id,
        address,
    })
}

/// Keeps the terminal's Ctrl-C from ending `command`, which starts or removes a container.
fn out_of_ctrl_c_reach(command: &mut Command) -> &mut Command {
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(command, 0);
    #[cfg(windows)]
    {
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x200;
        std::os::windows::process::CommandExt::creation_flags(command, CREATE_NEW_PROCESS_GROUP);
    }
    command
}

pub fn stop_container(container_id: &str) -> Result<()> {
    let Some(state) = inspect_container_state(container_id)? else {
        return Ok(());
    };

    if state.status == "running" {
        stop_running_container(container_id)?;
    }
    remove_container(container_id)
}

/// Best-effort reap of orphaned rlmesh-owned containers: only those whose
/// recorded owner process is gone, never this process's; individual Docker
/// failures are skipped.
pub fn reap_orphaned_containers() -> Result<Vec<String>> {
    let candidates = list_owned_containers()?;
    let self_pid = std::process::id();
    let self_pid_namespace = current_pid_namespace_id();
    let mut reaped = Vec::new();
    for candidate in candidates {
        // Never reap our own containers, even if the pid-liveness check is ambiguous.
        if candidate.owner_pid == Some(self_pid) {
            continue;
        }
        let owner_liveness = candidate
            .owner_pid
            .map_or(OwnerPidLiveness::Unknown, |pid| {
                owner_pid_liveness(
                    pid,
                    candidate.owner_pid_namespace.as_deref(),
                    self_pid_namespace.as_deref(),
                )
            });
        if !is_orphan(&candidate.status, candidate.owner_pid, owner_liveness) {
            continue;
        }
        if stop_container(&candidate.id).is_ok() {
            reaped.push(candidate.id);
        }
    }
    Ok(reaped)
}

fn stop_running_container(container_id: &str) -> Result<()> {
    let output = Command::new("docker")
        .args(["stop", container_id])
        .output()
        .context("failed to stop docker container")?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        if stderr.contains("No such container") {
            return Ok(());
        }
        bail!("docker stop failed: {}", stderr.trim());
    }
    Ok(())
}

/// Kills and removes a container at once (`docker rm -f`).
pub fn discard_container(container_id: &str) -> Result<()> {
    let output = out_of_ctrl_c_reach(&mut Command::new("docker"))
        .args(["rm", "-f", container_id])
        .output()
        .context("failed to remove docker container")?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        if stderr.contains("No such container") {
            return Ok(());
        }
        bail!("docker rm -f failed: {}", stderr.trim());
    }
    Ok(())
}

fn remove_container(container_id: &str) -> Result<()> {
    let output = Command::new("docker")
        .args(["rm", container_id])
        .output()
        .context("failed to remove docker container")?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        if stderr.contains("No such container") || stderr.contains("No such object") {
            return Ok(());
        }
        bail!("docker rm failed: {}", stderr.trim());
    }
    Ok(())
}

fn startup_failure_report(
    container_id: &str,
    container_name: &str,
    cause: &anyhow::Error,
    hint: Option<&str>,
) -> anyhow::Error {
    let inspected = inspect_container_state(container_id);
    let logs = container_logs(container_id);
    if let Ok(Some(state)) = &inspected
        && state.is_terminal()
    {
        let logs = logs
            .map(|logs| last_lines(&logs, CONTAINER_LOG_TAIL_LINES))
            .unwrap_or_else(|err| format!("<unavailable: {err}>"));
        return anyhow!(format_exit_report(
            state,
            container_id,
            container_name,
            &logs,
            hint
        ));
    }
    let state = match inspected {
        Ok(Some(state)) => state.summary(),
        Ok(None) => "container state: unavailable (container not found)".to_string(),
        Err(err) => format!("container state: unavailable ({err})"),
    };
    let logs = match logs {
        Ok(logs) if logs.trim().is_empty() => "container logs: <empty>".to_string(),
        Ok(logs) => format!(
            "container logs:\n{}",
            tail_text(&logs, CONTAINER_LOG_TAIL_BYTES)
        ),
        Err(err) => format!("container logs: unavailable ({err})"),
    };

    anyhow!(format_startup_failure_report(
        container_id,
        container_name,
        &cause.to_string(),
        &state,
        &logs,
        hint,
    ))
}

fn format_exit_report(
    state: &ContainerState,
    container_id: &str,
    container_name: &str,
    logs: &str,
    hint: Option<&str>,
) -> String {
    let exited = match state.exit_code {
        Some(code) => format!("the env container exited with code {code} during startup"),
        None => format!(
            "the env container stopped ({}) during startup",
            state.status
        ),
    };
    let logs = logs.trim_end();
    let mut report = if logs.is_empty() {
        format!("{exited}; it logged nothing")
    } else {
        format!("{exited}; its last log lines:\n{logs}")
    };
    if !state.error.trim().is_empty() {
        report.push_str(&format!("\ndocker: {}", state.error.trim()));
    }
    report.push_str(&format!(
        "\ncontainer id: {container_id}\ncontainer name: {container_name}"
    ));
    if let Some(hint) = hint {
        report.push_str("\nhint: ");
        report.push_str(hint);
    }
    report
}

fn last_lines(text: &str, lines: usize) -> String {
    let all: Vec<&str> = text.trim_end().lines().collect();
    let kept = all[all.len().saturating_sub(lines)..].join("\n");
    tail_text(&kept, CONTAINER_LOG_TAIL_BYTES)
}

fn container_logs(container_id: &str) -> Result<String> {
    let output = Command::new("docker")
        .args(["logs", container_id])
        .output()
        .context("failed to read docker logs")?;
    let mut logs = String::new();
    logs.push_str(&String::from_utf8_lossy(&output.stdout));
    if !output.stderr.is_empty() {
        if !logs.is_empty() {
            logs.push('\n');
        }
        logs.push_str(&String::from_utf8_lossy(&output.stderr));
    }
    Ok(rlmesh_session::address::redact_text(&logs))
}

fn write_build_context(spec: &EffectiveSandboxSpec, tempdir: &TempDir) -> Result<()> {
    if let Some(source_path) = spec.rlmesh_package.source_path() {
        let filename = source_path
            .file_name()
            .ok_or_else(|| anyhow!("RLMesh wheel path must have a filename"))?;
        let package_dir = tempdir.path().join("packages");
        fs::create_dir_all(&package_dir)
            .context("failed to create sandbox package build context")?;
        fs::copy(source_path, package_dir.join(filename))
            .with_context(|| format!("failed to copy RLMesh wheel {}", source_path.display()))?;
    }

    if let ResolvedEnvironmentSourceRef::Hf(source) = &spec.resolved_source {
        let EnvironmentSourceRef::Hf(requested_source) = &spec.requested_source else {
            bail!("resolved HF source did not match requested source");
        };
        hf::materialize_source(
            requested_source,
            &source.resolved_revision,
            &tempdir.path().join("source"),
        )?;
    }

    let dockerfile = render_dockerfile(spec)?;
    fs::write(tempdir.path().join("Dockerfile"), dockerfile)
        .context("failed to write generated Dockerfile")?;
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ContainerState {
    status: String,
    exit_code: Option<i32>,
    error: String,
}

impl ContainerState {
    fn is_terminal(&self) -> bool {
        matches!(self.status.as_str(), "dead" | "exited")
    }

    fn summary(&self) -> String {
        let exit_code = self
            .exit_code
            .map(|value| value.to_string())
            .unwrap_or_else(|| "unknown".to_string());
        if self.error.trim().is_empty() {
            format!(
                "container state: status={}, exit_code={exit_code}",
                self.status
            )
        } else {
            format!(
                "container state: status={}, exit_code={exit_code}, error={}",
                self.status, self.error
            )
        }
    }
}

#[derive(Debug, Clone, Serialize)]
struct BootstrapConfigFile {
    spec: BootstrapSpec,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum BootstrapSpec {
    Gym(GymBootstrapSpec),
    Hf(HfBootstrapSpec),
}

impl BootstrapSpec {
    fn from_effective_spec(spec: &EffectiveSandboxSpec) -> Result<Self> {
        Ok(match &spec.resolved_source {
            ResolvedEnvironmentSourceRef::Gym(source) => Self::Gym(GymBootstrapSpec {
                env_id: source.env_id.clone(),
                imports: spec.imports.clone(),
                kwargs: spec.kwargs.clone(),
                num_envs: spec.num_envs,
                vectorization_mode: spec.vectorization_mode.as_str().to_string(),
            }),
            ResolvedEnvironmentSourceRef::Hf(source) => Self::Hf(HfBootstrapSpec {
                source_subdir: "source".to_string(),
                suite: source.suite.clone(),
                task: source.task.clone(),
                imports: spec.imports.clone(),
                kwargs: spec.kwargs.clone(),
                num_envs: spec.num_envs,
                vectorization_mode: spec.vectorization_mode.as_str().to_string(),
            }),
        })
    }
}

#[derive(Debug, Clone, Serialize)]
struct GymBootstrapSpec {
    env_id: String,
    imports: Vec<String>,
    kwargs: std::collections::BTreeMap<String, serde_json::Value>,
    num_envs: usize,
    vectorization_mode: String,
}

#[derive(Debug, Clone, Serialize)]
struct HfBootstrapSpec {
    source_subdir: String,
    suite: Option<String>,
    task: Option<String>,
    imports: Vec<String>,
    kwargs: std::collections::BTreeMap<String, serde_json::Value>,
    num_envs: usize,
    vectorization_mode: String,
}

async fn wait_for_ready(address: &str, container_id: &str, timeout: Duration) -> Result<()> {
    let deadline = Instant::now() + timeout;

    loop {
        let options = rlmesh::lockstep::ConnectOptions {
            timeout: READY_PROBE_TIMEOUT,
            ..Default::default()
        };
        let probe = tokio::time::timeout(READY_PROBE_TIMEOUT, async {
            rlmesh::lockstep::connect(address, options)
                .await?
                .close()
                .await;
            Ok::<_, rlmesh::lockstep::GymError>(())
        })
        .await;

        match probe {
            Ok(Ok(())) => return Ok(()),
            Ok(Err(err)) => {
                if let Some(state) = container_terminated(container_id) {
                    bail!("sandbox container exited before ready ({state})");
                }
                if !err.is_transient() || Instant::now() >= deadline {
                    return Err(err.into());
                }
                tokio::time::sleep(Duration::from_millis(300)).await;
            }
            Err(_) if Instant::now() < deadline => {
                if let Some(state) = container_terminated(container_id) {
                    bail!("sandbox container exited before ready ({state})");
                }
                tokio::time::sleep(Duration::from_millis(300)).await;
            }
            Err(_) => bail!(
                "sandbox container did not respond within {} seconds",
                timeout.as_secs()
            ),
        }
    }
}

fn container_terminated(container_id: &str) -> Option<String> {
    confirmed_terminal_summary(inspect_container_state(container_id))
}

fn confirmed_terminal_summary(inspected: Result<Option<ContainerState>>) -> Option<String> {
    match inspected {
        Ok(Some(state)) if state.is_terminal() => Some(state.summary()),
        _ => None,
    }
}

fn render_dockerfile(spec: &EffectiveSandboxSpec) -> Result<String> {
    validate_dockerfile_token("base_image", &spec.base_image)?;

    let source_copy = match &spec.resolved_source {
        ResolvedEnvironmentSourceRef::Gym(_) => "",
        ResolvedEnvironmentSourceRef::Hf(_) => "COPY source /opt/rlmesh/source\n",
    };
    let package_copy = if spec.rlmesh_package.source_path().is_some() {
        "COPY packages /opt/rlmesh/packages\n"
    } else {
        ""
    };
    let package_command = render_package_install_command(spec);

    Ok(format!(
        "# syntax=docker/dockerfile:1.7\n\n\
FROM {}\n\n\
ENV PYTHONUNBUFFERED=1\n\n\
WORKDIR /opt/rlmesh\n\
{}\
{}\
\n\
RUN sh -lc {}\n\n\
# Written once the env answers, removed when it stops.\n\
ENV RLMESH_READY_FILE=/tmp/rlmesh-ready.json\n\
HEALTHCHECK --interval=2s --start-period=300s CMD test -f /tmp/rlmesh-ready.json\n\n\
ENTRYPOINT [\"python\", \"-m\", \"rlmesh._bootstrap.sandbox_env\"]\n",
        spec.base_image,
        source_copy,
        package_copy,
        shell_quote(&package_command),
    ))
}

fn render_bootstrap_json(spec: &EffectiveSandboxSpec) -> Result<String> {
    serde_json::to_string(&BootstrapConfigFile {
        spec: BootstrapSpec::from_effective_spec(spec)?,
    })
    .context("failed to serialize sandbox bootstrap payload")
}

fn render_package_install_command(spec: &EffectiveSandboxSpec) -> String {
    let mut parts = vec![
        "python -m pip install --no-cache-dir --upgrade pip".to_string(),
        format!(
            "python -m pip install --no-cache-dir {}",
            shell_quote(spec.rlmesh_package.install_ref())
        ),
        "python -m pip install --no-cache-dir gymnasium".to_string(),
    ];

    if matches!(&spec.resolved_source, ResolvedEnvironmentSourceRef::Hf(_)) {
        parts.push(
            "if [ -f /opt/rlmesh/source/requirements.txt ]; then python -m pip install --no-cache-dir -r /opt/rlmesh/source/requirements.txt; fi"
                .to_string(),
        );
    }

    if !spec.packages.is_empty() {
        let package_args = spec
            .packages
            .iter()
            .map(|package| shell_quote(package))
            .collect::<Vec<_>>()
            .join(" ");
        parts.push(format!(
            "python -m pip install --no-cache-dir {package_args}"
        ));
    }

    parts.join(" && ")
}

fn validate_dockerfile_token(label: &str, value: &str) -> Result<()> {
    anyhow::ensure!(
        !value.contains('\n') && !value.contains('\r'),
        "{label} must not contain newlines"
    );
    Ok(())
}

fn command_output(output: &std::process::Output) -> String {
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = stdout.trim();
    let stderr = stderr.trim();

    let mut sections = Vec::new();
    if !stdout.is_empty() {
        sections.push(format!("stdout:\n{stdout}"));
    }
    if !stderr.is_empty() {
        sections.push(format!("stderr:\n{stderr}"));
    }
    if sections.is_empty() {
        sections.push(format!("exit status: {}", output.status));
    }
    sections.join("\n")
}

const BUILD_MEMORY_HEADROOM: u64 = 8 * 1024 * 1024 * 1024;
const BUILD_MEMORY_FLOOR: u64 = 4 * 1024 * 1024 * 1024;

fn resolve_build_memory(raw: &str) -> Result<Option<String>> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "off" | "none" | "unbounded" => Ok(None),
        "auto" => Ok(Some(auto_build_memory())),
        _ => {
            let value = raw.trim();
            if is_docker_size(value) {
                Ok(Some(value.to_string()))
            } else {
                bail!(
                    "build_memory must be a docker size like \"20g\", or \"auto\"/\"off\"; got {value:?}"
                )
            }
        }
    }
}

fn is_docker_size(value: &str) -> bool {
    let lower = value.trim().to_ascii_lowercase();
    let without_b = lower.strip_suffix('b').unwrap_or(&lower);
    let number = without_b
        .strip_suffix(['k', 'm', 'g', 't'])
        .unwrap_or(without_b);
    !number.is_empty() && number.parse::<f64>().is_ok_and(|n| n > 0.0)
}

fn auto_build_memory() -> String {
    let total = host_total_ram_bytes().unwrap_or(BUILD_MEMORY_FLOOR + BUILD_MEMORY_HEADROOM);
    bounded_build_memory(total).to_string()
}

fn bounded_build_memory(total_ram: u64) -> u64 {
    total_ram
        .saturating_sub(BUILD_MEMORY_HEADROOM)
        .max(BUILD_MEMORY_FLOOR)
}

fn host_total_ram_bytes() -> Option<u64> {
    proc_meminfo_total().or_else(sysctl_memsize)
}

fn proc_meminfo_total() -> Option<u64> {
    fs::read_to_string("/proc/meminfo")
        .ok()?
        .lines()
        .find_map(|line| line.strip_prefix("MemTotal:"))
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|kb| kb.parse::<u64>().ok())
        .map(|kb| kb * 1024)
}

fn sysctl_memsize() -> Option<u64> {
    let output = Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8_lossy(&output.stdout).trim().parse().ok()
}

fn builder_name(memory: &str) -> String {
    let suffix: String = memory
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    format!("rlmesh-build-{suffix}")
}

fn ensure_bounded_builder(memory: &str) -> Result<String> {
    let name = builder_name(memory);
    if builder_exists(&name)? {
        return Ok(name);
    }
    let output = Command::new("docker")
        .args([
            "buildx",
            "create",
            "--name",
            &name,
            "--driver",
            "docker-container",
            "--driver-opt",
            &format!("memory={memory}"),
            "--driver-opt",
            &format!("memory-swap={memory}"),
        ])
        .output()
        .context("failed to create bounded docker buildx builder")?;
    if !output.status.success() {
        if builder_exists(&name)? {
            return Ok(name);
        }
        bail!(
            "failed to create bounded docker buildx builder:\n{}",
            command_output(&output)
        );
    }
    Ok(name)
}

fn builder_exists(name: &str) -> Result<bool> {
    Ok(Command::new("docker")
        .args(["buildx", "inspect", name])
        .output()
        .context("failed to inspect docker buildx builder")?
        .status
        .success())
}

fn format_startup_failure_report(
    container_id: &str,
    container_name: &str,
    cause: &str,
    state: &str,
    logs: &str,
    hint: Option<&str>,
) -> String {
    let mut report = format!(
        "sandbox container did not become ready: {cause}\ncontainer id: {container_id}\ncontainer name: {container_name}\n{state}\n{logs}"
    );
    if let Some(hint) = hint {
        report.push_str("\nhint: ");
        report.push_str(hint);
    }
    report
}

fn docker_run_args(
    container_name: &str,
    image_id: &str,
    bootstrap_json: &str,
    owner_pid: u32,
    host_port: u16,
) -> Vec<String> {
    let mut args = vec![
        "run".to_string(),
        "-d".to_string(),
        "--cap-drop".to_string(),
        "ALL".to_string(),
        "--security-opt".to_string(),
        "no-new-privileges".to_string(),
        "--label".to_string(),
        OWNER_LABEL.to_string(),
        "--label".to_string(),
        format!("{OWNER_PID_LABEL_KEY}={owner_pid}"),
    ];
    if let Some(pid_namespace) = current_pid_namespace_id() {
        args.extend([
            "--label".to_string(),
            format!("{OWNER_PID_NS_LABEL_KEY}={pid_namespace}"),
        ]);
    }
    args.extend([
        "--env".to_string(),
        format!("RLMESH_BOOTSTRAP_JSON={bootstrap_json}"),
        "--env".to_string(),
        format!("RLMESH_ADDRESS=0.0.0.0:{host_port}"),
        "--env".to_string(),
        format!("RLMESH_NAME={ENV_NAME}"),
        "--env".to_string(),
        HOST_IDENTITY_VAR.to_string(),
        "--name".to_string(),
        container_name.to_string(),
        "-p".to_string(),
        format!("127.0.0.1:{host_port}:{host_port}"),
        image_id.to_string(),
    ]);
    args
}

/// A free port on 127.0.0.1 to publish a container's session host on. Free
/// when checked: `docker run` reports a port taken since.
pub(crate) fn free_session_port() -> Result<u16> {
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).context("no free local port")?;
    Ok(listener.local_addr()?.port())
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct OwnedContainer {
    id: String,
    owner_pid: Option<u32>,
    owner_pid_namespace: Option<String>,
    status: String,
}

fn list_owned_containers() -> Result<Vec<OwnedContainer>> {
    let output = Command::new("docker")
        .args([
            "ps",
            "--all",
            "--no-trunc",
            "--filter",
            OWNER_LABEL_FILTER,
            "--format",
            REAP_PS_FORMAT,
        ])
        .output()
        .context("failed to list rlmesh sandbox containers")?;
    if !output.status.success() {
        bail!(
            "docker ps failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    Ok(parse_owned_containers(&String::from_utf8_lossy(
        &output.stdout,
    )))
}

fn parse_owned_containers(raw: &str) -> Vec<OwnedContainer> {
    raw.lines()
        .filter_map(|line| {
            let mut fields = line.split('|');
            let id = fields.next()?.trim();
            let owner_pid = fields.next().unwrap_or("").trim();
            let owner_pid_namespace_or_status = fields.next().unwrap_or("").trim();
            let status = fields.next();
            let (owner_pid_namespace, status) = match status {
                Some(status) => (
                    (!owner_pid_namespace_or_status.is_empty())
                        .then(|| owner_pid_namespace_or_status.to_string()),
                    status.trim(),
                ),
                None => (None, owner_pid_namespace_or_status),
            };
            if id.is_empty() || status.is_empty() {
                return None;
            }
            Some(OwnedContainer {
                id: id.to_string(),
                owner_pid: owner_pid.parse::<u32>().ok(),
                owner_pid_namespace,
                status: status.to_string(),
            })
        })
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OwnerPidLiveness {
    Alive,
    Dead,
    Unknown,
}

fn is_orphan(status: &str, owner_pid: Option<u32>, owner_liveness: OwnerPidLiveness) -> bool {
    match owner_pid {
        Some(_) => owner_liveness == OwnerPidLiveness::Dead,
        None => !is_running_status(status),
    }
}

fn is_running_status(status: &str) -> bool {
    status.eq_ignore_ascii_case("running")
}

fn owner_pid_liveness(
    pid: u32,
    owner_pid_namespace: Option<&str>,
    self_pid_namespace: Option<&str>,
) -> OwnerPidLiveness {
    match (owner_pid_namespace, self_pid_namespace) {
        (Some(owner), Some(current)) if owner == current => {
            if pid_is_alive(pid) {
                OwnerPidLiveness::Alive
            } else {
                OwnerPidLiveness::Dead
            }
        }
        _ => OwnerPidLiveness::Unknown,
    }
}

fn current_pid_namespace_id() -> Option<String> {
    fs::read_link("/proc/self/ns/pid")
        .ok()
        .map(|path| path.to_string_lossy().into_owned())
}

fn pid_is_alive(pid: u32) -> bool {
    #[cfg(target_os = "linux")]
    {
        std::path::Path::new(&format!("/proc/{pid}")).exists()
    }
    #[cfg(not(target_os = "linux"))]
    {
        std::process::Command::new("kill")
            .args(["-0", &pid.to_string()])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    }
}

fn inspect_container_state(container_id: &str) -> Result<Option<ContainerState>> {
    let output = Command::new("docker")
        .args([
            "inspect",
            "--format",
            "{{.State.Status}}\n{{.State.ExitCode}}\n{{.State.Error}}",
            container_id,
        ])
        .output()
        .context("failed to inspect docker container")?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        if stderr.contains("No such container") || stderr.contains("No such object") {
            return Ok(None);
        }
        bail!("docker inspect failed: {}", stderr.trim());
    }
    parse_container_state(&String::from_utf8_lossy(&output.stdout)).map(Some)
}

fn parse_container_state(raw: &str) -> Result<ContainerState> {
    let mut lines = raw.lines();
    let status = lines.next().unwrap_or_default().trim().to_string();
    if status.is_empty() {
        bail!("docker inspect did not report container status");
    }
    let exit_code = lines
        .next()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::parse::<i32>)
        .transpose()
        .context("docker inspect reported invalid container exit code")?;
    let error = lines.collect::<Vec<_>>().join("\n").trim().to_string();
    Ok(ContainerState {
        status,
        exit_code,
        error,
    })
}

fn tail_text(value: &str, max_bytes: usize) -> String {
    if value.len() <= max_bytes {
        return value.to_string();
    }

    let mut start = value.len() - max_bytes;
    while !value.is_char_boundary(start) {
        start += 1;
    }
    format!(
        "[truncated to last {max_bytes} bytes]\n{}",
        value[start..].trim_start()
    )
}

fn inspect_image_id(image_ref: &str) -> Result<Option<String>> {
    let output = Command::new("docker")
        .args(["image", "inspect", "--format", "{{.Id}}", image_ref])
        .output()
        .context("failed to inspect docker image id")?;
    if !output.status.success() {
        return Ok(None);
    }
    Ok(Some(
        String::from_utf8_lossy(&output.stdout).trim().to_string(),
    ))
}

#[cfg(test)]
mod tests;
