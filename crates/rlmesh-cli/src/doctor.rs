use std::io::Write;
use std::path::Path;
use std::time::Duration;

use anyhow::{Context, Result};
use rlmesh_doctor::{
    self as doctor, BenchOptions, CheckStatus, EnvProbeOptions, ModelProbeOptions, PROBE_REPORT,
    ProbeCheck, ProbeReport, ProbeSubject,
};

use crate::check::docker_inspect;
use crate::cli::{BenchArgs, DoctorArgs, ProbeImageArgs, ProbeKind};
use crate::container::{Container, RunExtras};
use crate::image_check::{self, DESCRIBE_LABEL, ImageConfig, Kind};
use crate::render::Style;

pub(crate) fn doctor(
    args: &DoctorArgs,
    broken_settings: Option<anyhow::Error>,
    stdout: &mut impl Write,
    style: Style,
) -> Result<i32> {
    let config = docker_inspect(&args.image.image)?;
    let describe = describe_label(&config);
    let kind = args.kind.unwrap_or_else(|| image_kind(&config));
    let output = args.output.clone();
    std::fs::create_dir_all(&output)
        .with_context(|| format!("create the output directory {}", output.display()))?;
    let image = &args.image;
    let name = image_check::parse_serve_command(&config).target;
    let mut report = off_runtime(|| match kind {
        ProbeKind::Env => probe_env(image, describe, &output, name),
        ProbeKind::Model => probe_model(image, describe),
    })?;
    report.checks.insert(0, image_config_check(&config));
    let mistyped = rlmesh::binding::settings::mistyped();
    report
        .checks
        .extend(settings_checks(broken_settings, &mistyped));
    if kind == ProbeKind::Env {
        report.env.repo = image.image.clone();
    }
    let report_path = output.join(PROBE_REPORT);
    std::fs::write(&report_path, serde_json::to_vec_pretty(&report)?)
        .with_context(|| format!("write {}", report_path.display()))?;
    if image.json {
        writeln!(stdout, "{}", serde_json::to_string_pretty(&report)?)?;
    } else {
        render_checks(&report, &image.image, stdout, style)?;
        writeln!(
            stdout,
            "{}  {}",
            style.muted("report "),
            report_path.display()
        )?;
        if let Some(preview) = &report.preview {
            writeln!(
                stdout,
                "{}  {}",
                style.muted("preview"),
                output.join(&preview.video).display()
            )?;
        }
    }
    Ok(i32::from(failed(&report)))
}

pub(crate) fn bench(args: &BenchArgs, stdout: &mut impl Write, style: Style) -> Result<i32> {
    let config = docker_inspect(&args.image.image)?;
    let describe = describe_label(&config);
    let image = &args.image;
    let result = off_runtime(|| -> Result<doctor::BenchResult> {
        let (model, reference) = start_model(image)?;
        let model = match model {
            Ok(model) => model,
            Err(error) => {
                return Ok(doctor::BenchResult {
                    report: doctor::failed_handshake(ProbeSubject::Model, &error),
                    single: Vec::new(),
                });
            }
        };
        let options = BenchOptions {
            probe: ModelProbeOptions {
                describe,
                reference_env: reference.as_ref().map(|env| env.address.clone()),
                connect_timeout: Duration::from_secs(image.timeout),
            },
            sizes: args.sizes.clone(),
            iterations: args.iterations,
            ..BenchOptions::default()
        };
        Ok(doctor::bench_model(&model.address, &options))
    })?;
    let report = &result.report;
    if image.json {
        writeln!(stdout, "{}", serde_json::to_string_pretty(report)?)?;
        return Ok(i32::from(failed(report)));
    }
    render_checks(report, &image.image, stdout, style)?;
    if !report.baseline.is_empty() {
        writeln!(
            stdout,
            "\n{}",
            style.bold("sessions   p50 ms   p95 ms   predicts/s")
        )?;
        for point in &report.baseline {
            writeln!(
                stdout,
                "{:>8} {:>8.2} {:>8.2} {:>12.1}",
                point.batch_size, point.p50_ms, point.p95_ms, point.predicts_per_s
            )?;
        }
    }
    let timing: Vec<_> = result
        .single
        .iter()
        .filter(|row| row.metric == "rpc.total" && row.unit == "ms")
        .collect();
    if !timing.is_empty() {
        writeln!(stdout, "\n{}", style.bold("one session, per call"))?;
        for row in timing {
            writeln!(
                stdout,
                "{:<22} p50 {:>8.2} ms  p95 {:>8.2} ms  ({} calls)",
                row.op, row.p50, row.p95, row.count
            )?;
        }
    }
    if let Some(size) = report.recommendation.max_batch_size {
        writeln!(
            stdout,
            "\n{}",
            style.success(&format!(
                "recommended max_batch_size={size} (batch_window_ms={})",
                report.recommendation.batch_window_ms.unwrap_or_default()
            ))
        )?;
    }
    Ok(i32::from(failed(report)))
}

fn probe_env(
    image: &ProbeImageArgs,
    describe: Option<serde_json::Value>,
    output: &Path,
    name: Option<String>,
) -> Result<ProbeReport> {
    let env = start(&image.image, "env", image, probed(image))?;
    let env = match env {
        Ok(env) => env,
        Err(error) => return Ok(doctor::failed_handshake(ProbeSubject::Environment, &error)),
    };
    let mut report = doctor::probe_env(
        &env.address,
        &EnvProbeOptions {
            describe,
            output_dir: Some(output.to_path_buf()),
            connect_timeout: Duration::from_secs(image.timeout),
            name,
        },
    );
    with_container_logs(&mut report, &env, "env");
    Ok(report)
}

fn probe_model(image: &ProbeImageArgs, describe: Option<serde_json::Value>) -> Result<ProbeReport> {
    let (model, reference) = start_model(image)?;
    let model = match model {
        Ok(model) => model,
        Err(error) => return Ok(doctor::failed_handshake(ProbeSubject::Model, &error)),
    };
    let mut report = doctor::probe_model(
        &model.address,
        &ModelProbeOptions {
            describe,
            reference_env: reference.as_ref().map(|env| env.address.clone()),
            connect_timeout: Duration::from_secs(image.timeout),
        },
    );
    if reference.is_some() {
        report.env.repo = image.env.clone().unwrap_or_default();
    }
    with_container_logs(&mut report, &model, "model");
    Ok(report)
}

fn with_container_logs(report: &mut ProbeReport, container: &Container, role: &str) {
    let Some(check) = report
        .checks
        .iter_mut()
        .find(|check| check.status == CheckStatus::Fail)
    else {
        return;
    };
    let logs = container.logs();
    let logs = logs.trim_end();
    if !logs.is_empty() {
        check
            .detail
            .push_str(&format!("\nthe {role} container's last log lines:\n{logs}"));
    }
}

fn start_model(image: &ProbeImageArgs) -> Result<(Result<Container, String>, Option<Container>)> {
    let reference =
        match &image.env {
            Some(env) => Some(start(env, "env", image, RunExtras::default())?.map_err(
                |error| anyhow::anyhow!("the reference env {env} did not start: {error}"),
            )?),
            None => None,
        };
    Ok((
        start(&image.image, "model", image, probed(image))?,
        reference,
    ))
}

fn probed(args: &ProbeImageArgs) -> RunExtras<'_> {
    RunExtras {
        volumes: &args.volumes,
        kwargs_json: args.kwargs_json.as_deref(),
    }
}

fn start(
    image: &str,
    name: &str,
    args: &ProbeImageArgs,
    extras: RunExtras<'_>,
) -> Result<Result<Container, String>> {
    let container = Container::start(image, name, args.gpus.as_deref(), extras)?;
    let address = container.address.clone();
    let ready = |attempt: Duration| match name {
        "env" => doctor::env_answers(&address),
        _ => doctor::model_answers(&address, attempt),
    };
    Ok(
        match container.wait_ready(Duration::from_secs(args.timeout), ready) {
            Ok(()) => Ok(container),
            Err(error) => Err(format!("{error:#}")),
        },
    )
}

// A blocking rlmesh call refuses to run on the CLI's async runtime.
fn off_runtime<T: Send>(work: impl FnOnce() -> Result<T> + Send) -> Result<T> {
    std::thread::scope(|scope| {
        scope
            .spawn(work)
            .join()
            .map_err(|_| anyhow::anyhow!("the probe thread panicked"))?
    })
}

fn describe_label(config: &ImageConfig) -> Option<serde_json::Value> {
    serde_json::from_str(config.labels.get(DESCRIBE_LABEL)?).ok()
}

fn image_kind(config: &ImageConfig) -> ProbeKind {
    let labelled = config
        .labels
        .get(DESCRIBE_LABEL)
        .and_then(|raw| image_check::parse_describe_label(raw).ok())
        .and_then(|label| label.kind);
    match labelled {
        Some(Kind::Env) => ProbeKind::Env,
        Some(Kind::Model) => ProbeKind::Model,
        None if image_check::parse_serve_command(config).env => ProbeKind::Env,
        None => ProbeKind::Model,
    }
}

fn image_config_check(config: &ImageConfig) -> ProbeCheck {
    let report = image_check::check_image(config, None);
    let (status, lines) = if !report.failed.is_empty() {
        (CheckStatus::Fail, &report.failed)
    } else if !report.warnings.is_empty() {
        (CheckStatus::Warn, &report.warnings)
    } else {
        (CheckStatus::Pass, &report.passed)
    };
    ProbeCheck::new("image_config", status, lines.join("; "))
        .metric("failed", report.failed.len() as f64)
        .metric("warnings", report.warnings.len() as f64)
}

/// Warnings, as they say nothing about the image.
fn settings_checks(broken: Option<anyhow::Error>, mistyped: &[rlmesh::Error]) -> Vec<ProbeCheck> {
    let broken =
        broken.map(|error| format!("{error}: every command that uses the platform refuses to run"));
    let mistyped = mistyped
        .iter()
        .map(|error| format!("{error}: what reads it on this machine refuses to serve or run"));
    broken
        .into_iter()
        .chain(mistyped)
        .map(|detail| ProbeCheck::new("settings", CheckStatus::Warn, detail))
        .collect()
}

fn failed(report: &ProbeReport) -> bool {
    report
        .checks
        .iter()
        .any(|check| check.status == CheckStatus::Fail)
}

fn predict_hint(report: &ProbeReport, image: &str) -> Option<String> {
    report
        .checks
        .iter()
        .any(|check| check.tags.iter().any(|tag| tag == doctor::ADAPTER_LESS))
        .then(|| {
            format!(
                "predict checks skipped: {image} declares no ModelSpec, so there are no \
                 inputs to probe it with. Declare one on the model (its `spec`), or pass \
                 --env <env-image> to check it against that env's spaces"
            )
        })
}

fn render_checks(
    report: &ProbeReport,
    image: &str,
    stdout: &mut impl Write,
    style: Style,
) -> Result<()> {
    let subject = match report.subject {
        ProbeSubject::Model => "model",
        ProbeSubject::Environment => "env",
    };
    let width = report
        .checks
        .iter()
        .map(|check| check.name.len())
        .max()
        .unwrap_or(0);
    let mut counts = [0usize; 4];
    for check in &report.checks {
        let (label, index) = match check.status {
            CheckStatus::Pass => (style.green("ok  "), 0),
            CheckStatus::Warn => (style.yellow("warn"), 1),
            CheckStatus::Fail => (style.red_bold("FAIL"), 2),
            CheckStatus::Skip => (style.muted("skip"), 3),
        };
        counts[index] += 1;
        writeln!(stdout, "{label}  {:<width$}  {}", check.name, check.detail)?;
    }
    if let Some(hint) = predict_hint(report, image) {
        writeln!(stdout, "{}  {hint}", style.yellow("note"))?;
    }
    let summary = format!(
        "{image} ({subject}): {} passed, {} warnings, {} failed, {} skipped",
        counts[0], counts[1], counts[2], counts[3]
    );
    match report.blocker() {
        Some(blocker) => writeln!(
            stdout,
            "{} {summary}; not runnable: {blocker}",
            style.red_bold("✗")
        )?,
        None if counts[2] > 0 => writeln!(stdout, "{} {summary}", style.red_bold("✗"))?,
        None => writeln!(stdout, "{}", style.success(&summary))?,
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn adapter_less_report() -> ProbeReport {
        let mut report = doctor::failed_handshake(ProbeSubject::Model, "");
        report.checks[0] = ProbeCheck::new(
            "handshake",
            CheckStatus::Warn,
            "model 0.2.0 on python 3.11 declares no ModelSpec (adapter-less)",
        )
        .tag(doctor::ADAPTER_LESS);
        for check in &mut report.checks[1..] {
            check.detail = "no ModelSpec to synthesize inputs from".into();
        }
        report
    }

    fn rendered(report: &ProbeReport) -> String {
        let mut out = Vec::new();
        render_checks(
            report,
            "my-policy:dev",
            &mut out,
            Style::for_terminal(false),
        )
        .unwrap();
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn a_broken_variable_is_a_finding_that_fails_no_image() {
        let mut report = adapter_less_report();
        let broken = anyhow::anyhow!("RLMESH_API_KEY is not valid Unicode");
        let mistyped = [rlmesh::Error::invalid_argument("POLICY is unknown")];
        report
            .checks
            .extend(settings_checks(Some(broken), &mistyped));
        let text = rendered(&report);
        assert!(
            text.contains("settings")
                && text.contains("RLMESH_API_KEY is not valid Unicode")
                && text.contains("POLICY is unknown"),
            "{text}"
        );
        assert!(!failed(&report));
    }

    #[test]
    fn skipped_predict_checks_say_how_to_get_them() {
        let text = rendered(&adapter_less_report());
        let note = text
            .lines()
            .find(|line| line.starts_with("note  "))
            .unwrap_or_else(|| panic!("{text}"));
        assert_eq!(
            note,
            "note  predict checks skipped: my-policy:dev declares no ModelSpec, so there are \
             no inputs to probe it with. Declare one on the model (its `spec`), or pass \
             --env <env-image> to check it against that env's spaces"
        );
        assert!(
            text.trim_end()
                .ends_with("0 passed, 1 warnings, 0 failed, 6 skipped"),
            "{text}"
        );
        let failed = doctor::failed_handshake(ProbeSubject::Model, "no answer");
        assert!(!rendered(&failed).contains("note"));
    }
}
