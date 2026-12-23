use super::*;

#[cfg(unix)]
fn fake_python(dir: &tempfile::TempDir, body: &str) -> Command {
    use std::os::unix::fs::PermissionsExt;
    let path = dir.path().join("python");
    std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    Command::new(path)
}

fn serving(entrypoint: &[&str], env: &[&str]) -> ImageConfig {
    ImageConfig {
        entrypoint: entrypoint.iter().map(|word| (*word).to_owned()).collect(),
        env: env.iter().map(|entry| (*entry).to_owned()).collect(),
        ..ImageConfig::default()
    }
}

fn described(config: &ImageConfig) -> String {
    let args = describe_run_args("img", config, Some("linux/amd64")).unwrap();
    let at = args.iter().position(|arg| arg == "--entrypoint").unwrap();
    args[at + 1..].join(" ")
}

#[test]
fn an_image_is_described_as_its_serve_command_resolves_it() {
    assert_eq!(
        described(&serving(
            &["python", "-m", "rlmesh.serve", "--env", "mods:make_env"],
            &[]
        )),
        "python img -m rlmesh._describe --env mods:make_env"
    );
    assert_eq!(
        described(&serving(
            &[
                "/opt/venv/bin/python",
                "-u",
                "-m",
                "rlmesh.serve",
                "pkg:Policy"
            ],
            &[]
        )),
        "/opt/venv/bin/python img -m rlmesh._describe --model pkg:Policy"
    );
    assert_eq!(
        described(&serving(
            &["python", "-m", "rlmesh.serve", "pkg:Policy"],
            &["RLMESH_SERVE_TARGET=pkg:Other"]
        )),
        "python img -m rlmesh._describe --model pkg:Other"
    );
    assert_eq!(
        described(&serving(
            &["python", "-m", "rlmesh.serve"],
            &["RLMESH_SERVE_TARGET=pkg:Policy"]
        )),
        "python img -m rlmesh._describe --model pkg:Policy"
    );
    assert_eq!(
        described(&serving(
            &["python", "-m", "rlmesh.serve", "--env", "sim:Env"],
            &["RLMESH_SERVE_TARGET=pkg:Policy"]
        )),
        "python img -m rlmesh._describe --env sim:Env"
    );
    let args = describe_run_args(
        "img",
        &serving(&["python", "-m", "rlmesh.serve", "pkg:Policy"], &[]),
        Some("linux/amd64"),
    )
    .unwrap();
    assert_eq!(
        args[..5],
        ["--rm", "--network", "none", "--platform", "linux/amd64"]
    );
}

#[test]
fn a_custom_entrypoint_names_no_class_to_describe() {
    let error = describe_run_args("img", &serving(&["python", "entrypoint.py"], &[]), None)
        .unwrap_err()
        .to_string();
    assert!(error.contains("python -m rlmesh.serve"), "{error}");
    assert!(
        error.contains("bake the dev.rlmesh.describe label"),
        "{error}"
    );
}

#[cfg(unix)]
#[test]
fn a_describe_that_outlives_its_deadline_is_stopped() {
    let mut command = Command::new("sleep");
    command.arg("30");
    let stopped = std::cell::Cell::new(false);
    let started = Instant::now();
    let error = run_bounded(command, Duration::from_millis(200), || stopped.set(true))
        .unwrap_err()
        .to_string();
    assert!(stopped.get());
    assert!(started.elapsed() < Duration::from_secs(10));
    assert!(error.contains("did not finish within"), "{error}");
    assert!(
        error.contains("bake the dev.rlmesh.describe label"),
        "{error}"
    );
}

#[test]
fn interpreter_discovery_prefers_rlmesh_python_then_probes_path() {
    let configured = python_command_from(Some(OsString::from("/opt/venv/bin/python")), |_| {
        panic!("configured interpreter is not probed")
    })
    .unwrap();
    assert_eq!(configured.get_program(), "/opt/venv/bin/python");
    let probed = python_command_from(Some(OsString::new()), |c| c == "python").unwrap();
    assert_eq!(probed.get_program(), "python");
    let first = python_command_from(None, |_| true).unwrap();
    assert_eq!(first.get_program(), "python3");
    let error = python_command_from(None, |_| false).unwrap_err();
    assert!(error.to_string().contains("RLMESH_PYTHON"), "{error}");
}

#[cfg(unix)]
#[test]
fn describe_passes_python_output_and_exit_code_through() {
    let dir = tempfile::tempdir().unwrap();
    let python = fake_python(&dir, r#"echo "args: $*"; echo "banner" >&2; exit 3"#);
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let code = describe_with(python, "pkg:Policy", true, &mut out, &mut err).unwrap();
    assert_eq!(code, 3);
    assert_eq!(
        String::from_utf8(out).unwrap(),
        "args: -m rlmesh._describe pkg:Policy --label\n"
    );
    assert_eq!(String::from_utf8(err).unwrap(), "banner\n");
}

#[cfg(unix)]
#[test]
fn python_report_is_parsed_from_stdout_regardless_of_exit_code() {
    let dir = tempfile::tempdir().unwrap();
    let python = fake_python(
        &dir,
        r#"read input; printf '{"failed":["x: %s"],"warnings":[],"not_checked":[],"passed":[]}
' "$input"; exit 1"#,
    );
    let report =
        run_python_report_with(python, &["--check-labels", "-", "--json"], Some("labels\n"))
            .unwrap();
    assert_eq!(report.failed, ["x: labels"]);
    let python = fake_python(&dir, r#"echo "Traceback" >&2; exit 1"#);
    let error = run_python_report_with(python, &["--check-entrypoint", "pkg:X"], None).unwrap_err();
    let text = format!("{error:#}");
    assert!(
        text.contains("exited 1 without a report") && text.contains("Traceback"),
        "{text}"
    );
}

#[test]
fn edition_target_defaults_to_this_build() {
    let args = |editions: &[&str], revision: Option<u32>| CheckImageArgs {
        image: "img:tag".to_owned(),
        platform_editions: editions.iter().map(|e| (*e).to_owned()).collect(),
        platform_wire_revision: revision,
        json: false,
    };
    let (target, against) = edition_target(&args(&[], None)).unwrap();
    assert_eq!(target, Some(EditionTarget::this_build()));
    let target = target.unwrap();
    assert_eq!(target.editions, Some(vec!["2026.12".to_owned()]));
    assert_eq!(
        target.wire_revision,
        Some(rlmesh_session::wire::version::WIRE_REVISION)
    );
    assert_eq!(
        against,
        format!("this rlmesh build ({})", env!("CARGO_PKG_VERSION"))
    );
    let (target, against) = edition_target(&args(&["2026.06", " "], Some(7))).unwrap();
    let target = target.unwrap();
    assert_eq!(target.editions, Some(vec!["2026.06".to_owned()]));
    assert_eq!(target.wire_revision, Some(7));
    assert_eq!(target.name, "the target platform");
    assert_eq!(
        against,
        "a platform with editions [\"2026.06\"] and session wire revision 7"
    );
    let (target, _) = edition_target(&args(&[], Some(7))).unwrap();
    assert_eq!(target.unwrap().editions, None);
    assert!(edition_target(&args(&[" "], None)).is_err());
}

#[test]
fn merge_deep_drops_what_the_other_side_already_said() {
    let mut report = CheckReport {
        failed: vec![
            "labels: dev.rlmesh.package schemaVersion 2 is not the supported version 1".to_owned(),
            "labels: the describe label was generated on macos".to_owned(),
            "variant: requires accel.cuda needs accel.vendor".to_owned(),
        ],
        not_checked: vec!["editions: describe carries no workflow_edition".to_owned()],
        ..CheckReport::default()
    };
    let deep = CheckReport {
        failed: vec![
            "dev.rlmesh.package schemaVersion 2 is not the supported version 1".to_owned(),
        ],
        warnings: vec!["dev.rlmesh.describe model_spec: x declares no class-level spec".to_owned()],
        not_checked: vec![
            "dev.rlmesh.describe runtime: describe carries no workflow editions".to_owned(),
            "no dev.rlmesh.describe label: a runner reads describe off the handshake".to_owned(),
        ],
        passed: vec!["dev.rlmesh.describe runtime: rlmesh-realtime-v1".to_owned()],
    };
    merge_deep(&mut report, deep);
    assert_eq!(
        report.failed,
        [
            "labels: the describe label was generated on macos",
            "variant: requires accel.cuda needs accel.vendor",
            "dev.rlmesh.package schemaVersion 2 is not the supported version 1",
        ]
    );
    assert_eq!(report.warnings.len(), 1);
    assert_eq!(report.not_checked.len(), 1, "{report:?}");
    assert!(report.passed.is_empty(), "{report:?}");
}

#[test]
fn render_lists_every_bucket_and_exits_on_failures() {
    let report = CheckReport {
        failed: vec!["entrypoint: bad".to_owned()],
        warnings: vec!["ports: none".to_owned()],
        not_checked: vec!["editions: later".to_owned()],
        passed: vec!["platform: linux/amd64".to_owned()],
    };
    let mut out = Vec::new();
    let code = render(
        &report,
        "img:tag",
        false,
        &mut out,
        Style::for_terminal(false),
    )
    .unwrap();
    let text = String::from_utf8(out).unwrap();
    assert_eq!(code, 1);
    assert!(text.contains("FAIL  entrypoint: bad"), "{text}");
    assert!(text.contains("warn  ports: none"), "{text}");
    assert!(text.contains("skip  editions: later"), "{text}");
    assert!(text.contains("ok    platform: linux/amd64"), "{text}");
    assert!(
        text.contains("img:tag: 1 failed, 1 warnings, 1 not checked"),
        "{text}"
    );

    let mut out = Vec::new();
    let code = render(
        &CheckReport::default(),
        "x",
        true,
        &mut out,
        Style::for_terminal(false),
    )
    .unwrap();
    assert_eq!(code, 0);
    let parsed: CheckReport = serde_json::from_slice(&out).unwrap();
    assert_eq!(parsed, CheckReport::default());
}

#[test]
fn render_leaves_an_invite_baked_into_a_command_or_env_out_of_text_and_json() {
    let (_, key) = rlmesh_session::address::launch_identity().unwrap();
    let invite = format!("10.0.0.5:7447/eval#{key}.naamy/env");
    let report = CheckReport {
        failed: Vec::new(),
        warnings: vec![format!(
            "env: image-level ENV RLMESH_ADDRESS={invite} is set"
        )],
        not_checked: vec![format!("entrypoint: command `serve --address {invite}`")],
        passed: Vec::new(),
    };
    let key = key.to_string();
    let (secret, host) = key.split_once('.').unwrap();
    for json in [false, true] {
        let mut out = Vec::new();
        render(&report, "img", json, &mut out, Style::for_terminal(false)).unwrap();
        let text = String::from_utf8(out).unwrap();
        for part in [secret, host, ".naamy"] {
            assert!(!text.contains(part), "{part} in {text}");
        }
        assert!(text.contains("10.0.0.5:7447/eval#…/env"), "{text}");
    }
}

#[test]
fn describing_an_image_forwards_the_suites_its_command_bakes() {
    let config = serving(
        &[
            "python",
            "-m",
            "rlmesh.serve",
            "--suites",
            "classical",
            "--env",
            "pkg:Env",
        ],
        &[],
    );
    let args = describe_run_args("img", &config, None).unwrap();
    let at = args.iter().position(|a| a == "-e").expect("an -e");
    assert_eq!(args[at + 1], "RLMESH_PAIR_SUITES=classical");
    assert!(at < args.iter().position(|a| a == "img").unwrap());
    let plain = describe_run_args(
        "img",
        &serving(&["python", "-m", "rlmesh.serve", "pkg:M"], &[]),
        None,
    )
    .unwrap();
    assert!(!plain.iter().any(|a| a.starts_with("RLMESH_PAIR_SUITES")));
}
