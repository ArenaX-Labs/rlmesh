//! Tests of `rlmesh registry publish`.

use super::testing::*;
use super::*;
use serde_json::json;

#[test]
fn dry_run_prints_the_summary_and_the_index_without_pushing() {
    let registry = three_variants();
    let dir = tempfile::tempdir().unwrap();
    let package = dir.path().join("version.json");
    std::fs::write(
        &package,
        r#"{"checkpoints":[{"name":"base","uri":"hf://org/pi0","default":true}]}"#,
    )
    .unwrap();
    let mut args = args("reg.example/ns/pi0:v3", SOURCES);
    args.dry_run = true;
    args.channel = Some("latest".to_owned());
    args.tags = vec!["v3.0".to_owned()];
    args.index_package = Some(package);
    let (result, out) = run(&registry, &args);
    assert_eq!(result.unwrap(), 0, "{out}");

    let created = registry.created.borrow();
    assert_eq!(created.len(), 1);
    assert_eq!(
        created[0],
        [
            "--dry-run",
            "--tag",
            "reg.example/ns/pi0:v3",
            "--tag",
            "reg.example/ns/pi0:v3.0",
            "--tag",
            "reg.example/ns/pi0:latest",
            "--annotation",
            r#"index:dev.rlmesh.package={"checkpoints":[{"default":true,"name":"base","uri":"hf://org/pi0"}],"schemaVersion":1}"#,
            &format!("reg.example/ns/pi0@{}", digest('1')),
            &format!("reg.example/ns/pi0@{}", digest('2')),
            &format!("reg.example/ns/pi0@{}", digest('j')),
        ]
    );
    assert!(
        out.starts_with("Dry run: would publish reg.example/ns/pi0:v3 (3 variants)"),
        "{out}"
    );
    let header = out.lines().find(|l| l.starts_with("VARIANT")).unwrap();
    for column in [
        "KIND", "PLATFORM", "PRIORITY", "FACETS", "REQUIRES", "ROWS", "IMAGE",
    ] {
        assert!(header.contains(column), "{header}");
    }
    let row = out.lines().find(|l| l.starts_with("torch-cuda12")).unwrap();
    for cell in [
        "model",
        "linux/amd64",
        "10",
        "accel=cuda, framework=torch",
        "accel.cuda>=12.4",
        "torch-cuda12*",
    ] {
        assert!(row.contains(cell), "{cell:?} not in {row:?}");
    }
    assert!(
        row.ends_with("reg.example/ns/pi0:v3-cuda12 (cccccccccccc)"),
        "{row}"
    );
    let row = out.lines().find(|l| l.starts_with("torch-rocm6")).unwrap();
    assert!(row.contains("accel.gfx in [gfx942,gfx90a]"), "{row}");
    assert!(row.contains("accel=rocm"), "inferred facet: {row}");
    let row = out.lines().find(|l| l.starts_with("jax")).unwrap();
    assert!(row.contains("accel=cpu, framework=jax"), "{row}");
    assert!(row.contains("jax-osmesa, jax-egl"), "{row}");
    assert!(out.contains("* the version's default row"), "{out}");
    assert!(out.contains("(nothing pushed)"), "{out}");
    assert!(
        out.contains("application/vnd.oci.image.index.v1+json"),
        "{out}"
    );
    assert!(!out.contains("warn"), "{out}");
}

#[test]
fn publish_pushes_and_reports_the_index_digest() {
    let registry = three_variants();
    let (result, out) = run(&registry, &args("reg.example/ns/pi0:v3", SOURCES));
    assert_eq!(result.unwrap(), 0, "{out}");
    let created = registry.created.borrow();
    assert_eq!(created.len(), 2);
    assert!(created[0].contains(&"--dry-run".to_owned()));
    assert!(!created[1].contains(&"--dry-run".to_owned()));
    assert!(!created[1].contains(&"--annotation".to_owned()));
    let published = registry.digest_of("reg.example/ns/pi0:v3");
    assert_eq!(
        published,
        sha256(&registry.raw("reg.example/ns/pi0:v3").unwrap())
    );
    assert!(
        out.contains(&format!("Published reg.example/ns/pi0@{published}")),
        "{out}"
    );
    assert!(out.contains("tagged reg.example/ns/pi0:v3"), "{out}");
}

#[test]
fn a_lone_index_source_passes_its_annotation_through_checked() {
    let mut registry = FakeRegistry::default();
    registry.add(
        "r/x:a",
        Some('i'),
        'a',
        oci_config(
            &[],
            MODEL,
            Some(json!({"schemaVersion": 1, "name": "pi0", "variant": {"key": "a"}})),
        ),
    );
    let annotate = |registry: &FakeRegistry, package: Value| {
        let mut index = buildkit_index(&digest('a'), ("linux", "amd64"));
        index["digest"] = Value::from(digest('i'));
        index["annotations"] = json!({PACKAGE_LABEL: package.to_string()});
        registry.insert("r/x:a", &index);
    };
    let mut publish = args("r/x:v1", &["r/x:a"]);
    publish.dry_run = true;

    annotate(
        &registry,
        json!({"schemaVersion": 2, "checkpoints": [{"name": "stale"}]}),
    );
    let (result, _) = run(&registry, &publish);
    let error = format!("{:#}", result.unwrap_err());
    assert!(
        error.contains(
            "r/x:a: the dev.rlmesh.package annotation on its index schemaVersion 2 is not \
             the supported version 1; it would be kept on the published version"
        ),
        "{error}"
    );
    assert!(registry.created.borrow().is_empty());

    annotate(
        &registry,
        json!({"schemaVersion": 1, "name": "old", "variant": {"key": "a"}, "profiles": []}),
    );
    let (result, out) = run(&registry, &publish);
    assert_eq!(result.unwrap(), 0, "{out}");
    for needle in [
        "r/x:a: the dev.rlmesh.package annotation on its index is kept on the published \
         version",
        "index annotation keys ignored (they belong on the child images): profiles, variant",
        "r/x:a: sets name differently from the index annotation, which wins",
    ] {
        assert!(out.contains(needle), "{needle:?} not in:\n{out}");
    }
    assert!(
        !registry.created.borrow()[0].contains(&"--annotation".to_owned()),
        "{:?}",
        registry.created.borrow()
    );

    registry.add("r/x:b", None, 'b', keyed("b"));
    publish.sources.push("r/x:b".to_owned());
    let (result, out) = run(&registry, &publish);
    assert_eq!(result.unwrap(), 0, "{out}");
    assert!(
        out.contains(
            "r/x:a: the dev.rlmesh.package annotation on its index is not carried into the \
             version"
        ),
        "{out}"
    );
    assert!(!out.contains("is kept"), "{out}");
}

#[test]
fn a_failed_check_after_the_push_moves_only_target_and_says_how_to_recover() {
    let registry = three_variants();
    let dir = tempfile::tempdir().unwrap();
    let (target, extra, channel) = (
        "reg.example/ns/pi0:v3",
        "reg.example/ns/pi0:v3.0",
        "reg.example/ns/pi0:latest",
    );
    let mut publish = args(target, SOURCES);
    publish.tags = vec!["v3.0".to_owned()];
    publish.channel = Some("latest".to_owned());
    publish.index_package = Some(version_json(&dir, r#"{"checkpoints":[]}"#));

    registry.mangle.set(Some(|index| {
        index.as_object_mut().unwrap().remove("annotations");
    }));
    let (result, _) = run(&registry, &publish);
    let error = format!("{:#}", result.unwrap_err());
    let stored = registry.digest_of(target);
    for needle in [
        format!(
            "pushed {target} ({stored}), but the registry holds an index without the \
             dev.rlmesh.package annotation --index-package sets; no other tag was moved"
        ),
        format!(
            "{target} did not exist before this run, so it holds only this push: publish \
             again with --force once the cause is fixed"
        ),
    ] {
        assert!(error.contains(&needle), "{needle:?} not in:\n{error}");
    }
    assert_eq!(registry.pushes(), 1, "only TARGET was pushed");
    for tag in [extra, channel] {
        assert!(registry.manifest(tag).is_err(), "{tag} did not move");
    }

    registry.mangle.set(None);
    let error = format!("{:#}", run(&registry, &publish).0.unwrap_err());
    assert!(
        error.contains(&format!("{target} already points at {stored}")),
        "{error}"
    );
    assert_eq!(registry.pushes(), 1);
    publish.force = true;
    let (result, out) = run(&registry, &publish);
    assert_eq!(result.unwrap(), 0, "{out}");
    let version = registry.digest_of(target);
    assert_ne!(version, stored);
    for tag in [extra, channel] {
        assert_eq!(registry.digest_of(tag), version, "{tag}");
    }
    let pushed: Value = serde_json::from_str(&registry.raw(target).unwrap()).unwrap();
    assert!(pushed["annotations"][PACKAGE_LABEL].is_string(), "{pushed}");

    registry.mangle.set(Some(|index| {
        index["manifests"].as_array_mut().unwrap().reverse();
    }));
    let mut over = args(target, &SOURCES[..2]);
    over.channel = Some("latest".to_owned());
    over.force = true;
    let error = format!("{:#}", run(&registry, &over).0.unwrap_err());
    for needle in [
        "but the registry holds an index other than the one assembled".to_owned(),
        format!(
            "{target} pointed at {version} before this run; restore it with `docker buildx \
             imagetools create --tag {target} reg.example/ns/pi0@{version}`"
        ),
    ] {
        assert!(error.contains(&needle), "{needle:?} not in:\n{error}");
    }
    assert_eq!(registry.digest_of(channel), version);
}

const MANIFEST: &str = r#"
name = "pi0"

[[checkpoints]]
name = "base"
uri = "hf://org/pi0"
default = true

[variant.cuda12]
target = "cuda"
build_args.TORCH_INDEX = "https://download.pytorch.org/whl/cu124"
accel.vendor = "nvidia"
accel.cuda = ">=12.4"

[variant.cpu]
dockerfile = "Dockerfile.cpu"
"#;

fn manifest_setup() -> (tempfile::TempDir, FakeRegistry, FakeBuilder, PublishArgs) {
    manifest_setup_with(true)
}

fn manifest_setup_with(
    described: bool,
) -> (tempfile::TempDir, FakeRegistry, FakeBuilder, PublishArgs) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rlmesh.toml");
    std::fs::write(&path, MANIFEST).unwrap();
    let (manifest, _) = manifest::load(&path).unwrap();
    let mut registry = FakeRegistry::default();
    for (variant, seed, env) in [
        (&manifest.variants[0], 'c', &["CUDA_VERSION=12.4.1"][..]),
        (&manifest.variants[1], 'p', &[][..]),
    ] {
        let mut config: Value = serde_json::from_str(&oci_config(
            env,
            MODEL,
            Some(Value::Object(variant.label.clone())),
        ))
        .unwrap();
        if described {
            config["config"]["Labels"][DESCRIBE_LABEL] = Value::from(ENVELOPE);
        }
        registry.add(
            &format!("reg.example/ns/pi0:built-{}", variant.key),
            None,
            seed,
            config.to_string(),
        );
    }
    let builder = FakeBuilder {
        digests: [("cuda12".to_owned(), 'c'), ("cpu".to_owned(), 'p')].into(),
        ..FakeBuilder::default()
    };
    let mut args = args("reg.example/ns/pi0:v3", &[]);
    args.config = Some(path);
    (dir, registry, builder, args)
}

#[test]
fn a_manifest_builds_each_variant_then_publishes_them_as_one_version() {
    let (dir, registry, builder, args) = manifest_setup();
    let (result, out) = run_with(&registry, &builder, &args);
    assert_eq!(result.unwrap(), 0, "{out}");

    let builds = builder.builds.borrow();
    assert_eq!(builds.len(), 2);
    let first = &builds[0];
    let after = |flag: &str| first[first.iter().position(|arg| arg == flag).unwrap() + 1].clone();
    assert_eq!(
        after("--file"),
        dir.path().join("Dockerfile").display().to_string()
    );
    assert_eq!(after("--platform"), "linux/amd64");
    assert_eq!(after("--target"), "cuda");
    assert!(
        !builds[1].contains(&"--target".to_owned()),
        "the cpu build takes the last stage"
    );
    assert_eq!(
        after("--build-arg"),
        "TORCH_INDEX=https://download.pytorch.org/whl/cu124"
    );
    assert_eq!(
        after("--output"),
        "type=image,name=reg.example/ns/pi0:v3-cuda12,push=true,oci-mediatypes=true"
    );
    let label: Value = serde_json::from_str(
        after("--label")
            .strip_prefix("dev.rlmesh.package=")
            .unwrap(),
    )
    .unwrap();
    assert_eq!(
        label["variant"],
        json!({"key": "cuda12", "requires": {"accel.vendor": "nvidia", "accel.cuda": ">=12.4"}})
    );
    assert_eq!(first.last().unwrap(), &dir.path().display().to_string());
    assert!(builds[1].contains(&dir.path().join("Dockerfile.cpu").display().to_string()));

    let pushed = registry.created.borrow();
    let create = pushed
        .iter()
        .find(|args| !args.contains(&"--dry-run".to_owned()))
        .unwrap();
    assert_eq!(
        create[create.len() - 3..],
        [
            r#"index:dev.rlmesh.package={"checkpoints":[{"default":true,"name":"base","uri":"hf://org/pi0"}],"name":"pi0","schemaVersion":1}"#.to_owned(),
            format!("reg.example/ns/pi0@{}", digest('c')),
            format!("reg.example/ns/pi0@{}", digest('p')),
        ]
    );
    assert!(
        out.contains(&format!(
            "built reg.example/ns/pi0:v3-cuda12 ({})",
            digest('c')
        )),
        "{out}"
    );
    assert!(out.contains("Published reg.example/ns/pi0@"), "{out}");
}

#[test]
fn a_manifest_build_is_described_in_its_loaded_image_and_pushed_with_the_describe_label() {
    let (dir, registry, mut builder, args) = manifest_setup();
    let cpu = r#"{"schema_version":1,"kind":"model","target":{"entrypoint":"pi0:Cpu"}}"#;
    builder.envelopes.insert("cpu".to_owned(), cpu.to_owned());
    let (result, out) = run_with(&registry, &builder, &args);
    assert_eq!(result.unwrap(), 0, "{out}");

    let loads = builder.loads.borrow();
    let builds = builder.builds.borrow();
    assert_eq!(loads.len(), 2);
    let output =
        |argv: &[String]| argv[argv.iter().position(|a| a == "--output").unwrap() + 1].clone();
    assert_eq!(
        output(&loads[0]),
        format!("type=docker,name={}", build::scratch_tag("cuda12"))
    );
    assert_eq!(loads[0].last().unwrap(), &dir.path().display().to_string());
    assert_eq!(
        loads[0][..loads[0].len() - 3],
        builds[0][..loads[0].len() - 3],
        "the push build repeats the described one"
    );
    assert!(
        builds[1].contains(&format!("dev.rlmesh.describe={cpu}")),
        "{:?}",
        builds[1]
    );
}

#[test]
fn every_variant_is_described_before_any_is_pushed() {
    let (_dir, registry, mut builder, args) = manifest_setup();
    builder.envelopes.insert(
        "cpu".to_owned(),
        r#"{"schema_version":1,"kind":"model","model_spec":{"error":"no GPU"}}"#.to_owned(),
    );
    let (result, out) = run_with(&registry, &builder, &args);
    let error = format!("{:#}", result.unwrap_err());
    assert!(error.contains("describing variant cpu of"), "{error}");
    assert_eq!(builder.loads.borrow().len(), 2, "{out}");
    assert!(builder.builds.borrow().is_empty(), "nothing pushed");
    assert!(registry.created.borrow().is_empty());
}

#[test]
fn a_describe_envelope_labels_a_build_only_when_it_is_a_clean_json_object() {
    let valid = r#"{"schema_version":1,"kind":"env","env_spec":{"action_space":{}}}"#;
    assert_eq!(build::checked_envelope(valid).unwrap(), valid);
    for (raw, needle) in [
        ("", "not a JSON object"),
        (
            "RLMesh shim v1\n{\"schema_version\":1}",
            "not a JSON object",
        ),
        ("[1]", "not a JSON object"),
        (r#"{"schema_version":2,"kind":"env"}"#, "schema_version"),
        (
            r#"{"schema_version":1,"kind":"env","env_spec":{"error":"no display","error_type":"OSError"}}"#,
            "env_spec carries an error",
        ),
        (
            r#"{"schema_version":1,"kind":"model","model_spec":{"error":"bad spec"}}"#,
            "model_spec carries an error",
        ),
    ] {
        let error = build::checked_envelope(raw).unwrap_err().to_string();
        assert!(error.contains(needle), "{raw:?}: {error}");
    }
    let error =
        build::checked_envelope(r#"{"schema_version":1,"kind":"env","env_spec":{"error":"x"}}"#)
            .unwrap_err()
            .to_string();
    assert!(
        error.contains("bake the dev.rlmesh.describe label"),
        "{error}"
    );
}

#[test]
fn a_manifest_dry_run_builds_nothing_and_shows_the_plan() {
    let (_dir, registry, builder, mut args) = manifest_setup();
    args.dry_run = true;
    let (result, out) = run_with(&registry, &builder, &args);
    assert_eq!(result.unwrap(), 0, "{out}");
    assert!(builder.builds.borrow().is_empty());
    assert!(registry.created.borrow().is_empty());
    assert!(
        out.starts_with("Dry run: would build and publish reg.example/ns/pi0:v3 (2 variants"),
        "{out}"
    );
    let row = out.lines().find(|l| l.starts_with("cuda12")).unwrap();
    assert!(row.contains("accel.cuda>=12.4"), "{row}");
    assert!(row.contains("cuda12*"), "{row}");
    let row = out.lines().find(|l| l.starts_with("cpu")).unwrap();
    assert!(row.contains("(inferred from the image)"), "{row}");
    assert!(
        out.contains("--label dev.rlmesh.package=<cuda12 label>"),
        "{out}"
    );
    let describe = out.rfind("  describe ").unwrap();
    let push = out
        .find("--label dev.rlmesh.describe=<its describe envelope>")
        .unwrap();
    assert!(
        describe < push,
        "every describe precedes every push:\n{out}"
    );
}

#[test]
fn a_manifest_dry_run_prints_its_builds_and_labels_as_json() {
    let (dir, registry, builder, mut args) = manifest_setup();
    args.dry_run = true;
    args.json = true;
    let (result, out) = run_with(&registry, &builder, &args);
    assert_eq!(result.unwrap(), 0, "{out}");
    let plan: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(
        plan["index"],
        json!({"schemaVersion": 1, "name": "pi0",
               "checkpoints": [{"name": "base", "uri": "hf://org/pi0", "default": true}]})
    );
    let keys: Vec<&str> = plan["variants"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v["key"].as_str().unwrap())
        .collect();
    assert_eq!(keys, ["cuda12", "cpu"]);
    assert_eq!(
        plan["variants"][1]["dockerfile"],
        json!(dir.path().join("Dockerfile.cpu"))
    );
    assert_eq!(
        plan["variants"][1]["label"]["variant"],
        json!({"key": "cpu"})
    );
    assert_eq!(plan["variants"][1]["tag"], "reg.example/ns/pi0:v3-cpu");
    assert_eq!(plan["warnings"], json!([]));
}

#[test]
fn a_failed_build_publishes_nothing() {
    let (_dir, registry, mut builder, args) = manifest_setup();
    builder.digests.remove("cpu");
    let (result, out) = run_with(&registry, &builder, &args);
    let error = format!("{:#}", result.unwrap_err());
    assert!(error.contains("building variant cpu of"), "{error}");
    assert_eq!(registry.pushes(), 0, "{out}");
}

#[test]
fn a_version_tag_in_use_is_refused_before_anything_is_built() {
    let (_dir, registry, builder, mut args) = manifest_setup();
    registry.insert(
        "reg.example/ns/pi0:v3",
        &json!({"mediaType": "application/vnd.oci.image.index.v1+json",
                "digest": digest('x')}),
    );
    let (result, _) = run_with(&registry, &builder, &args);
    let error = format!("{:#}", result.unwrap_err());
    assert!(
        error.contains("reg.example/ns/pi0:v3 already holds a version"),
        "{error}"
    );
    assert!(builder.builds.borrow().is_empty());

    args.force = true;
    let (result, out) = run_with(&registry, &builder, &args);
    assert_eq!(result.unwrap(), 0, "{out}");
    assert_eq!(builder.builds.borrow().len(), 2);
}

fn land_builds(registry: &FakeRegistry, target: &str) {
    for key in ["cuda12", "cpu"] {
        let view = registry.manifest(&format!("reg.example/ns/pi0:built-{key}"));
        registry.insert_raw(&format!("{target}-{key}"), &view.unwrap());
    }
}

#[test]
fn a_manifest_publish_stopped_after_target_finishes_on_a_rerun_without_rebuilding() {
    let (_dir, registry, builder, mut publish) = manifest_setup();
    let (target, extra, channel) = (
        "reg.example/ns/pi0:v3",
        "reg.example/ns/pi0:v3.0",
        "reg.example/ns/pi0:latest",
    );
    publish.tags = vec!["v3.0".to_owned()];
    publish.channel = Some("latest".to_owned());
    registry.failing.borrow_mut().push(extra.to_owned());
    let (result, _) = run_with(&registry, &builder, &publish);
    land_builds(&registry, target);
    let error = format!("{:#}", result.unwrap_err());
    let version = registry.digest_of(target);
    for needle in [
        format!(
            "{target} holds the version at {version}, but pointing {extra}, {channel} at it failed"
        ),
        format!(
            "point them yourself with `docker buildx imagetools create --tag {extra} --tag \
             {channel} reg.example/ns/pi0@{version}`, or run the same publish again: TARGET \
             already holds the index of the builds just pushed, so nothing is rebuilt"
        ),
    ] {
        assert!(error.contains(&needle), "{needle:?} not in:\n{error}");
    }
    assert_eq!(builder.builds.borrow().len(), 2);

    registry.failing.borrow_mut().clear();
    let pushes = registry.pushes();
    let (result, out) = run_with(&registry, &builder, &publish);
    assert_eq!(result.unwrap(), 0, "{out}");
    assert!(
        out.contains(&format!(
            "{target} already holds the index of the builds at {target}-cuda12, \
             {target}-cpu, whose labels match"
        )),
        "{out}"
    );
    assert_eq!(builder.builds.borrow().len(), 2, "nothing rebuilt");
    assert_eq!(registry.pushes(), pushes + 1, "only the other tags");
    for tag in [target, extra, channel] {
        assert_eq!(registry.digest_of(tag), version, "{tag}");
    }

    let (result, out) = run_with(&registry, &builder, &publish);
    assert_eq!(result.unwrap(), 0, "{out}");
    assert!(out.contains("Already published"), "{out}");
    publish.dry_run = true;
    let (result, out) = run_with(&registry, &builder, &publish);
    assert_eq!(result.unwrap(), 0, "{out}");
    assert!(out.contains("would finish it from them"), "{out}");
    publish.dry_run = false;

    publish.force = true;
    let (result, out) = run_with(&registry, &builder, &publish);
    assert_eq!(result.unwrap(), 0, "{out}");
    assert_eq!(builder.builds.borrow().len(), 4);
}

#[test]
fn builds_without_a_describe_label_do_not_finish_a_publish() {
    let (_dir, registry, builder, publish) = manifest_setup_with(false);
    let target = "reg.example/ns/pi0:v3";
    let (result, out) = run_with(&registry, &builder, &publish);
    assert_eq!(result.unwrap(), 0, "{out}");
    land_builds(&registry, target);

    let (result, out) = run_with(&registry, &builder, &publish);
    let error = format!("{:#}", result.unwrap_err());
    assert!(
        error.contains(&format!("{target} already holds a version")),
        "{error}\n{out}"
    );
    assert_eq!(builder.builds.borrow().len(), 2, "nothing rebuilt");
}

#[test]
fn builds_whose_labels_no_longer_match_the_file_do_not_finish_a_publish() {
    let (_dir, registry, builder, publish) = manifest_setup();
    let target = "reg.example/ns/pi0:v3";
    let (result, out) = run_with(&registry, &builder, &publish);
    assert_eq!(result.unwrap(), 0, "{out}");
    land_builds(&registry, target);

    let path = publish.config.clone().unwrap();
    std::fs::write(
        &path,
        MANIFEST.replace("[variant.cpu]", "[variant.cpu]\npriority = 1"),
    )
    .unwrap();
    let (result, out) = run_with(&registry, &builder, &publish);
    let error = format!("{:#}", result.unwrap_err());
    for needle in [
        format!("{target} already holds a version"),
        format!(
            "{target}-cpu already holds {}, which is not a build of variant cpu",
            digest('p')
        ),
    ] {
        assert!(
            error.contains(&needle),
            "{needle:?} not in:\n{error}\n{out}"
        );
    }
    assert!(!error.contains("v3-cuda12 already holds"), "{error}");
    assert_eq!(builder.builds.borrow().len(), 2);
}

#[test]
fn a_manifest_dry_run_fails_on_a_version_tag_the_real_run_refuses() {
    let (_dir, registry, builder, mut publish) = manifest_setup();
    publish.dry_run = true;
    publish.tags = vec!["v3.0".to_owned()];
    registry.insert(
        "reg.example/ns/pi0:v3.0",
        &json!({"mediaType": "application/vnd.oci.image.index.v1+json",
                "digest": digest('x')}),
    );
    registry.insert_raw(
        "reg.example/ns/pi0:v3",
        "ERROR: unexpected status from HEAD request: 401 Unauthorized",
    );
    let (result, out) = run_with(&registry, &builder, &publish);
    let error = format!("{:#}", result.unwrap_err());
    for needle in [
        "cannot publish reg.example/ns/pi0:v3:",
        "reg.example/ns/pi0:v3 could not be read (ERROR: unexpected status from HEAD \
         request: 401 Unauthorized)",
        "reg.example/ns/pi0:v3.0 already holds a version",
    ] {
        assert!(error.contains(needle), "{needle:?} not in:\n{error}");
    }
    assert!(out.starts_with("Dry run: would build and publish"), "{out}");
    assert!(builder.builds.borrow().is_empty());
    assert!(registry.created.borrow().is_empty());
}

#[test]
fn a_build_tag_holding_another_image_is_refused_before_anything_is_built() {
    let (_dir, mut registry, builder, mut publish) = manifest_setup();
    registry.add("reg.example/ns/pi0:v3-cpu", None, 'o', keyed("other"));
    registry.insert_raw(
        "reg.example/ns/pi0:v3-cuda12",
        "ERROR: unexpected status from HEAD request: 500 Internal Server Error",
    );
    for dry_run in [true, false] {
        publish.dry_run = dry_run;
        let (result, _) = run_with(&registry, &builder, &publish);
        let error = format!("{:#}", result.unwrap_err());
        for needle in [
            format!(
                "reg.example/ns/pi0:v3-cpu already holds {}, which is not a build of \
                 variant cpu",
                digest('o')
            ),
            "building the variant would overwrite it: publish under a new tag, or pass \
             --force"
                .to_owned(),
            "reg.example/ns/pi0:v3-cuda12 could not be read".to_owned(),
        ] {
            assert!(error.contains(&needle), "{needle:?} not in:\n{error}");
        }
        assert!(builder.builds.borrow().is_empty());
    }

    land_builds(&registry, "reg.example/ns/pi0:v3");
    publish.dry_run = false;
    let (result, out) = run_with(&registry, &builder, &publish);
    assert_eq!(result.unwrap(), 0, "{out}");
    assert_eq!(builder.builds.borrow().len(), 2);

    let (_dir, mut registry, builder, mut publish) = manifest_setup();
    registry.add("reg.example/ns/pi0:v3-cpu", None, 'o', keyed("other"));
    publish.force = true;
    let (result, out) = run_with(&registry, &builder, &publish);
    assert_eq!(result.unwrap(), 0, "{out}");
    assert_eq!(builder.builds.borrow().len(), 2);
}
