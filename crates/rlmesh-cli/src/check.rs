//! `rlmesh check`, `rlmesh check-image`, and `rlmesh describe`: the pre-push
//! checks.

use crate::cli::{CheckArgs, CheckImageArgs, DescribeArgs};
use crate::image_check::{
    self, CheckReport, DESCRIBE_LABEL, EditionTarget, ImageConfig, PACKAGE_LABEL,
};
use crate::render::Style;

use anyhow::{Context, Result, bail};
use std::ffi::OsString;
use std::io::Read;
use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const DESCRIBE_MODULE: &str = "rlmesh._describe";

pub(crate) fn check_image(
    args: &CheckImageArgs,
    stdout: &mut impl Write,
    style: Style,
) -> Result<i32> {
    let config = docker_inspect(&args.image)?;
    let (target, against) = edition_target(args)?;
    let mut report = image_check::check_image(&config, target.as_ref());
    let present: Vec<&str> = [DESCRIBE_LABEL, PACKAGE_LABEL]
        .into_iter()
        .filter(|label| config.labels.contains_key(*label))
        .collect();
    if !present.is_empty() {
        let labels = serde_json::to_string(&config.labels)?;
        match run_python_report(&["--check-labels", "-", "--json"], Some(&labels)) {
            Ok(deep) => merge_deep(&mut report, deep),
            Err(error) => report.not_checked.push(format!(
                "labels: {} not validated ({error:#}); install rlmesh in the Python on PATH \
                 or set RLMESH_PYTHON",
                present
                    .iter()
                    .map(|label| match *label {
                        PACKAGE_LABEL => format!("{PACKAGE_LABEL} checkpoints"),
                        other => format!("{other} contents"),
                    })
                    .collect::<Vec<_>>()
                    .join(" and ")
            )),
        }
    }
    render(
        &report,
        &format!("{} against {against}", args.image),
        args.json,
        stdout,
        style,
    )
}

fn merge_deep(report: &mut CheckReport, mut deep: CheckReport) {
    let rust_wrapper = |message: &String| message.starts_with("labels: dev.rlmesh.");
    report.failed.retain(|message| !rust_wrapper(message));
    report.warnings.retain(|message| !rust_wrapper(message));
    let python_runtime = |message: &String| {
        message
            .strip_prefix(DESCRIBE_LABEL)
            .is_some_and(|rest| rest.starts_with(" runtime:"))
    };
    deep.failed.retain(|message| !python_runtime(message));
    deep.warnings.retain(|message| !python_runtime(message));
    deep.not_checked.retain(|message| {
        !python_runtime(message) && !message.starts_with(&format!("no {DESCRIBE_LABEL} label"))
    });
    deep.passed.retain(|message| !python_runtime(message));
    report.extend(deep);
}

pub(crate) fn check_target(args: &CheckArgs, stdout: &mut impl Write, style: Style) -> Result<i32> {
    let report = run_python_report(&["--check-entrypoint", &args.target, "--json"], None)?;
    render(&report, &args.target, args.json, stdout, style)
}

pub(crate) fn describe(
    args: &DescribeArgs,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
) -> Result<i32> {
    describe_with(python_command()?, &args.target, args.label, stdout, stderr)
}

fn describe_with(
    mut python: Command,
    target: &str,
    label: bool,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
) -> Result<i32> {
    let mut argv = vec![target];
    if label {
        argv.push("--label");
    }
    let output = python
        .arg("-m")
        .arg(DESCRIBE_MODULE)
        .args(&argv)
        .stdin(Stdio::null())
        .output()
        .context("running python -m rlmesh._describe")?;
    stdout.write_all(&output.stdout)?;
    stderr.write_all(&output.stderr)?;
    Ok(output.status.code().unwrap_or(1))
}

fn edition_target(args: &CheckImageArgs) -> Result<(Option<EditionTarget>, String)> {
    if args.platform_editions.is_empty() && args.platform_wire_revision.is_none() {
        return Ok((
            Some(EditionTarget::this_build()),
            format!("this rlmesh build ({})", env!("CARGO_PKG_VERSION")),
        ));
    }
    let editions = (!args.platform_editions.is_empty())
        .then(|| image_check::platform_editions(&args.platform_editions));
    if editions.as_ref().is_some_and(Vec::is_empty) {
        bail!("--platform-editions names no edition");
    }
    let mut against = Vec::new();
    if let Some(editions) = &editions {
        against.push(format!("editions {editions:?}"));
    }
    if let Some(revision) = args.platform_wire_revision {
        against.push(format!("session wire revision {revision}"));
    }
    Ok((
        Some(EditionTarget::platform(
            editions,
            args.platform_wire_revision,
        )),
        format!("a platform with {}", against.join(" and ")),
    ))
}

pub(crate) fn docker_inspect(image: &str) -> Result<ImageConfig> {
    let output = Command::new("docker")
        .args(["image", "inspect", image])
        .stdin(Stdio::null())
        .output()
        .context("running docker image inspect (is docker installed?)")?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stderr = stderr.trim();
        bail!(
            "docker image inspect {image} failed: {}",
            if stderr.is_empty() {
                "is docker running?"
            } else {
                stderr
            }
        );
    }
    ImageConfig::from_docker_inspect(&String::from_utf8_lossy(&output.stdout))
        .map_err(anyhow::Error::msg)
}

/// How long describing an image may take: it runs the class's `prepare()` and
/// `make()`.
const DESCRIBE_DEADLINE: Duration = Duration::from_secs(600);

/// The `docker run` arguments (after `run`) that describe what the local
/// `image` serves, as `python -m rlmesh.serve` resolves it: the `--env` target,
/// else `RLMESH_SERVE_TARGET`, else the model positional.
pub(crate) fn describe_run_args(
    image: &str,
    config: &ImageConfig,
    platform: Option<&str>,
) -> Result<Vec<String>> {
    let command = image_check::parse_serve_command(config);
    let target = match (command.serve, command.env) {
        (None, _) => None,
        (Some(_), true) => command.target.clone(),
        (Some(_), false) => config
            .env_value("RLMESH_SERVE_TARGET")
            .filter(|target| !target.is_empty())
            .map(str::to_owned)
            .or_else(|| command.target.clone()),
    };
    let (Some(serve), Some(target)) = (command.serve, target) else {
        bail!(
            "its command does not run `python -m rlmesh.serve MODULE:CLASS`, so nothing names \
             the class to describe: serve it that way, or bake the {DESCRIBE_LABEL} label into \
             the image"
        );
    };
    let python = command.argv[..serve - 1]
        .iter()
        .rev()
        .find(|word| !word.starts_with('-'))
        .map_or("python", String::as_str);
    let mut args: Vec<String> = ["--rm", "--network", "none"].map(str::to_owned).into();
    if let Some(platform) = platform {
        args.extend(["--platform".to_owned(), platform.to_owned()]);
    }
    if let Some(suites) = &command.suites {
        args.extend(["-e".to_owned(), format!("RLMESH_PAIR_SUITES={suites}")]);
    }
    args.extend(["--entrypoint", python, image, "-m", DESCRIBE_MODULE].map(str::to_owned));
    args.push(if command.env { "--env" } else { "--model" }.to_owned());
    args.push(target);
    Ok(args)
}

/// Run `docker run ARGS` and return what it printed, removing the container if
/// it outlives [`DESCRIBE_DEADLINE`].
pub(crate) fn run_describe(args: &[String]) -> Result<String> {
    static RUNS: AtomicUsize = AtomicUsize::new(0);
    let name = format!(
        "rlmesh-describe-{}-{}",
        std::process::id(),
        RUNS.fetch_add(1, Ordering::Relaxed)
    );
    let mut command = Command::new("docker");
    command.args(["run", "--name", &name]).args(args);
    run_bounded(command, DESCRIBE_DEADLINE, || {
        let _ = Command::new("docker")
            .args(["rm", "--force", &name])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    })
}

fn run_bounded(mut command: Command, deadline: Duration, stop: impl FnOnce()) -> Result<String> {
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("running docker run")?;
    let (mut out, mut err) = (
        child.stdout.take().context("docker run without stdout")?,
        child.stderr.take().context("docker run without stderr")?,
    );
    let stdout = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        let _ = out.read_to_end(&mut bytes);
        bytes
    });
    let stderr = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        let _ = err.read_to_end(&mut bytes);
        bytes
    });
    let started = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break Some(status);
        }
        if started.elapsed() >= deadline {
            stop();
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    let stdout = stdout.join().unwrap_or_default();
    let stderr = String::from_utf8_lossy(&stderr.join().unwrap_or_default()).into_owned();
    let Some(status) = status else {
        bail!(
            "{DESCRIBE_MODULE} did not finish within {}s; bake the {DESCRIBE_LABEL} label into \
             the image instead",
            deadline.as_secs()
        );
    };
    if !status.success() {
        let tail: Vec<&str> = stderr.lines().rev().take(8).collect();
        bail!(
            "{DESCRIBE_MODULE} failed:\n{}",
            tail.into_iter().rev().collect::<Vec<_>>().join("\n")
        );
    }
    Ok(String::from_utf8(stdout)
        .context("rlmesh._describe printed no UTF-8")?
        .trim()
        .to_owned())
}

fn run_python_report(args: &[&str], stdin: Option<&str>) -> Result<CheckReport> {
    run_python_report_with(python_command()?, args, stdin)
}

fn run_python_report_with(
    mut command: Command,
    args: &[&str],
    stdin: Option<&str>,
) -> Result<CheckReport> {
    command.arg("-m").arg(DESCRIBE_MODULE).args(args);
    let output = match stdin {
        Some(input) => {
            let mut child = command
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .context("running python -m rlmesh._describe")?;
            child
                .stdin
                .take()
                .context("python stdin")?
                .write_all(input.as_bytes())?;
            child.wait_with_output()?
        }
        None => command
            .stdin(Stdio::null())
            .output()
            .context("running python -m rlmesh._describe")?,
    };
    let stdout = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str(stdout.trim()).with_context(|| {
        let stderr = String::from_utf8_lossy(&output.stderr);
        format!(
            "python -m rlmesh._describe {} exited {} without a report{}",
            args.join(" "),
            output.status.code().unwrap_or(-1),
            tail(stderr.trim()),
        )
    })
}

fn tail(stderr: &str) -> String {
    if stderr.is_empty() {
        return String::new();
    }
    let lines: Vec<&str> = stderr.lines().collect();
    let start = lines.len().saturating_sub(12);
    format!(":\n{}", lines[start..].join("\n"))
}

/// The interpreter carrying the rlmesh package: `RLMESH_PYTHON`, else the first
/// of `python3` / `python` that imports `rlmesh`.
pub(crate) fn python_command() -> Result<Command> {
    python_command_from(std::env::var_os("RLMESH_PYTHON"), imports_rlmesh)
}

fn python_command_from(
    configured: Option<OsString>,
    imports_rlmesh: impl Fn(&str) -> bool,
) -> Result<Command> {
    if let Some(python) = configured.filter(|value| !value.is_empty()) {
        return Ok(Command::new(python));
    }
    for candidate in ["python3", "python"] {
        if imports_rlmesh(candidate) {
            return Ok(Command::new(candidate));
        }
    }
    bail!(
        "no python with the rlmesh package on PATH (tried python3, python); set RLMESH_PYTHON \
         to the interpreter that has it"
    )
}

fn imports_rlmesh(candidate: &str) -> bool {
    Command::new(candidate)
        .arg("-c")
        .arg("import rlmesh")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

fn render(
    report: &CheckReport,
    subject: &str,
    json: bool,
    stdout: &mut impl Write,
    style: Style,
) -> Result<i32> {
    let report = &report.redacted();
    if json {
        writeln!(stdout, "{}", serde_json::to_string_pretty(report)?)?;
        return Ok(i32::from(!report.ok()));
    }
    for message in &report.failed {
        writeln!(stdout, "{}  {message}", style.red_bold("FAIL"))?;
    }
    for message in &report.warnings {
        writeln!(stdout, "{}  {message}", style.yellow("warn"))?;
    }
    for message in &report.not_checked {
        writeln!(stdout, "{}  {message}", style.muted("skip"))?;
    }
    for message in &report.passed {
        writeln!(stdout, "{}  {message}", style.green("ok  "))?;
    }
    let summary = format!(
        "{} failed, {} warnings, {} not checked",
        report.failed.len(),
        report.warnings.len(),
        report.not_checked.len()
    );
    if report.ok() {
        writeln!(
            stdout,
            "{}",
            style.success(&format!("{subject}: {summary}"))
        )?;
        Ok(0)
    } else {
        writeln!(stdout, "{} {subject}: {summary}", style.red_bold("✗"))?;
        Ok(1)
    }
}

#[cfg(test)]
mod tests;
