use super::*;
use crate::publish::source::resolve_source;
use crate::publish::testing::*;
use serde_json::json;

#[test]
fn every_problem_is_reported_before_anything_is_created() {
    let mut registry = three_variants();
    registry.add(
        "reg.example/ns/pi0:dup",
        None,
        'd',
        oci_config(
            &[],
            MODEL,
            Some(json!({"schemaVersion": 1, "variant": {"key": "torch-cuda12"}})),
        ),
    );
    registry.add(
        "reg.example/ns/pi0:env",
        None,
        'e',
        oci_config(
            &[],
            ENV,
            Some(json!({"schemaVersion": 1, "variant": {"key": "sim"}})),
        ),
    );
    registry.add(
        "reg.example/ns/pi0:nolabel",
        None,
        'n',
        oci_config(&[], MODEL, None),
    );
    let mut empty: Value = serde_json::from_str(&oci_config(&[], MODEL, None)).unwrap();
    empty["config"]["Labels"][PACKAGE_LABEL] = Value::from("");
    registry.add("reg.example/ns/pi0:empty", None, 'm', empty.to_string());
    registry.add(
        "reg.example/ns/pi0:nokey",
        None,
        'k',
        oci_config(
            &[],
            MODEL,
            Some(json!({"schemaVersion": 1, "profiles": []})),
        ),
    );
    registry.add(
        "reg.example/ns/pi0:badreq",
        None,
        'b',
        oci_config(
            &[],
            MODEL,
            Some(json!({"schemaVersion": 1,
            "variant": {"key": "bad", "requires": {"accel.cuda": ">12"}}})),
        ),
    );
    let windows = buildkit_index(&digest('w'), ("windows", "amd64"));
    registry.insert("reg.example/ns/pi0:win", &windows);
    let mut multi = buildkit_index(&digest('x'), ("linux", "amd64"));
    multi["manifests"]
        .as_array_mut()
        .unwrap()
        .push(json!({"digest": digest('y'), "platform": {"os": "linux", "architecture": "arm64"}}));
    registry.insert("reg.example/ns/pi0:multi", &multi);

    let sources = [
        "reg.example/ns/pi0:v3-cuda12",
        "reg.example/ns/pi0:dup",
        "reg.example/ns/pi0:env",
        "reg.example/ns/pi0:nolabel",
        "reg.example/ns/pi0:empty",
        "reg.example/ns/pi0:nokey",
        "reg.example/ns/pi0:badreq",
        "reg.example/ns/pi0:win",
        "reg.example/ns/pi0:multi",
        "reg.example/ns/pi0:missing",
    ];
    let mut args = args("reg.example/ns/pi0:v3", &sources);
    args.dry_run = true;
    let (result, out) = run(&registry, &args);
    let error = format!("{:#}", result.unwrap_err());
    assert!(registry.created.borrow().is_empty(), "nothing is created");
    for needle in [
        "cannot publish reg.example/ns/pi0:v3:",
        "reg.example/ns/pi0:win holds a windows/amd64 image; the platform runs linux images only",
        "reg.example/ns/pi0:multi is an index of 2 images (linux/amd64, linux/arm64)",
        "reg.example/ns/pi0:missing: not found",
        "reg.example/ns/pi0:nolabel: no dev.rlmesh.package label",
        "reg.example/ns/pi0:empty: no dev.rlmesh.package label",
        "reg.example/ns/pi0:nokey: dev.rlmesh.package declares no variant block",
        "reg.example/ns/pi0:badreq: variant: requires accel.cuda needs accel.vendor",
        "variant.key \"torch-cuda12\" is declared by reg.example/ns/pi0:v3-cuda12 and reg.example/ns/pi0:dup",
        "mixed kinds: env (reg.example/ns/pi0:env) vs model (",
    ] {
        assert!(error.contains(needle), "{needle:?} not in:\n{error}");
    }
    assert!(out.lines().any(|l| l.starts_with("sim ")), "{out}");
}

#[test]
fn non_linux_bare_manifests_and_unknown_kinds() {
    let mut registry = FakeRegistry::default();
    let mut config: Value = serde_json::from_str(&oci_config(&[], &[], None)).unwrap();
    config["os"] = Value::from("windows");
    registry.add("r/x:win", None, 'w', config.to_string());
    let child = resolve_source(&registry, "r/x:win").unwrap_err();
    assert!(
        format!("{child:#}").contains("is a windows/amd64 image"),
        "{child:#}"
    );

    registry.add(
        "r/x:custom",
        None,
        'c',
        oci_config(
            &[],
            &["./serve.sh"],
            Some(json!({"schemaVersion": 1, "variant": {"key": "a"}})),
        ),
    );
    let child = resolve_source(&registry, "r/x:custom").unwrap();
    let (variants, warnings, errors) = check_variants(vec![child]);
    assert!(errors.is_empty(), "{errors:?}");
    assert_eq!(variants[0].kind, None);
    assert!(warnings[0].contains("kind unknown"), "{warnings:?}");
}

#[test]
fn index_package_is_version_level_only() {
    assert_eq!(
        index_package(r#"{"checkpoints":[]}"#, "f").unwrap(),
        (r#"{"checkpoints":[],"schemaVersion":1}"#.to_owned(), vec![])
    );
    let (_, warnings) = index_package(r#"{"rev":3,"variant":{"key":"a"},"tags":[]}"#, "f").unwrap();
    assert_eq!(
        warnings,
        ["f: index annotation keys ignored (they belong on the child images): tags, variant"]
    );
    for (raw, needle) in [
        ("[]", "must be a JSON object"),
        ("{", "not valid JSON"),
        (r#"{"schemaVersion":2}"#, "schemaVersion 2"),
    ] {
        let error = format!("{:#}", index_package(raw, "f").unwrap_err());
        assert!(error.contains(needle), "{raw}: {error}");
    }
}

#[test]
fn the_index_annotation_wins_over_children_and_is_warned_about() {
    let mut registry = FakeRegistry::default();
    registry.add(
        "r/x:a",
        None,
        'a',
        oci_config(
            &[],
            MODEL,
            Some(json!({"schemaVersion": 1, "name": "old",
            "variant": {"key": "a"}})),
        ),
    );
    let dir = tempfile::tempdir().unwrap();
    let package = dir.path().join("version.json");
    std::fs::write(&package, r#"{"name":"pi0","tags":["gpu"]}"#).unwrap();
    let mut publish = args("r/x:v1", &["r/x:a"]);
    publish.dry_run = true;
    publish.index_package = Some(package);
    let (result, out) = run(&registry, &publish);
    assert_eq!(result.unwrap(), 0, "{out}");
    assert!(
        out.contains("index annotation keys ignored (they belong on the child images): tags"),
        "{out}"
    );
    assert!(
        out.contains("r/x:a: sets name differently from the index annotation, which wins"),
        "{out}"
    );
}

#[test]
fn rows_are_unique_across_the_version_and_one_child_must_be_schedulable() {
    let mut registry = FakeRegistry::default();
    registry.add(
        "r/x:a",
        None,
        'a',
        oci_config(
            &[],
            MODEL,
            Some(json!({"schemaVersion": 1, "variant": {"key": "cuda12"},
            "profiles": [{"key": "egl", "default": true}]})),
        ),
    );
    registry.add(
        "r/x:b",
        None,
        'b',
        oci_config(
            &[],
            MODEL,
            Some(json!({"schemaVersion": 1, "variant": {"key": "cuda12-egl"}})),
        ),
    );
    let (result, _) = run(&registry, &args("r/x:v1", &["r/x:a", "r/x:b"]));
    let error = format!("{:#}", result.unwrap_err());
    assert!(
        error.contains("row key \"cuda12-egl\" is derived by r/x:a and r/x:b"),
        "{error}"
    );

    let mut arm: Value = serde_json::from_str(&oci_config(
        &[],
        MODEL,
        Some(json!({"schemaVersion": 1, "variant": {"key": "arm"}})),
    ))
    .unwrap();
    arm["architecture"] = Value::from("arm64");
    registry.add("r/x:arm", None, 'r', arm.to_string());
    let (result, out) = run(&registry, &args("r/x:v1", &["r/x:arm"]));
    let error = format!("{:#}", result.unwrap_err());
    assert!(error.contains("no child is linux/amd64"), "{error}");
    assert!(
        out.contains("linux/amd64") && out.contains("status excluded"),
        "{out}"
    );
    assert!(out.contains("linux/arm64 (excluded)"), "{out}");
}

#[test]
fn the_assembled_index_must_keep_the_annotation() {
    assert_eq!(
        annotation_dropped(&json!({"mediaType": OCI_INDEX,
            "annotations": {PACKAGE_LABEL: "{}"}})),
        None
    );
    let list = annotation_dropped(
        &json!({"mediaType": "application/vnd.docker.distribution.manifest.list.v2+json"}),
    )
    .unwrap();
    assert!(
        list.contains("not an OCI image index, so the --index-package annotation is dropped"),
        "{list}"
    );
    let bare = annotation_dropped(&json!({"mediaType": OCI_INDEX})).unwrap();
    assert!(
        bare.contains("without the dev.rlmesh.package annotation"),
        "{bare}"
    );
}

fn child(
    registry: &mut FakeRegistry,
    reference: &str,
    config: String,
    label: Option<&str>,
) -> Child {
    let mut config: Value = serde_json::from_str(&config).unwrap();
    if let Some(label) = label {
        config["config"]["Labels"][PACKAGE_LABEL] = Value::from(label);
    }
    registry.add(reference, None, 'a', config.to_string());
    resolve_source(registry, reference).unwrap()
}

#[test]
fn a_child_label_is_a_version_1_object() {
    let mut registry = FakeRegistry::default();
    for (label, error) in [
        ("[]", "r/x:a: dev.rlmesh.package must be a JSON object"),
        (
            "{",
            "r/x:a: dev.rlmesh.package is not valid JSON: EOF while parsing an object at line \
                 1 column 1",
        ),
        (
            " ",
            "r/x:a: no dev.rlmesh.package label; each child needs one declaring its \
                 variant.key",
        ),
    ] {
        let child = child(&mut registry, "r/x:a", keyed("a"), Some(label));
        assert_eq!(package_object(&child).unwrap_err(), error, "{label:?}");
    }
    for (package, error) in [
        (json!({"schemaVersion": 1}), None),
        (
            json!({"schemaVersion": 2}),
            Some("r/x:a: dev.rlmesh.package schemaVersion 2 is not the supported version 1"),
        ),
        (
            json!({}),
            Some("r/x:a: dev.rlmesh.package schemaVersion null is not the supported version 1"),
        ),
    ] {
        let Value::Object(package) = package else {
            unreachable!()
        };
        assert_eq!(
            unsupported_schema_version("r/x:a", &package).as_deref(),
            error
        );
    }
    let child = child(
        &mut registry,
        "r/x:a",
        keyed("a"),
        Some(r#"{"schemaVersion": 2, "variant": {"key": "a"}}"#),
    );
    let (variants, _, errors) = check_variants(vec![child]);
    assert_eq!(variants.len(), 1);
    assert_eq!(
        errors,
        ["r/x:a: dev.rlmesh.package schemaVersion 2 is not the supported version 1"]
    );
}

#[test]
fn set_rules_report_each_collision_once() {
    let mut registry = FakeRegistry::default();
    let profiles = |key: &str| {
        oci_config(
            &[],
            MODEL,
            Some(json!({"schemaVersion": 1, "variant": {"key": key},
                "profiles": [{"key": "egl", "default": true}]})),
        )
    };
    let a = child(&mut registry, "r/x:a", profiles("a"), None);
    let b = child(&mut registry, "r/x:b", profiles("a"), None);
    let (variants, _, errors) = check_variants(vec![a, b]);
    assert_eq!(
        errors,
        [
            "variant.key \"a\" is declared by r/x:a and r/x:b; keys must be unique within a \
              version"
        ]
    );
    assert!(colliding_rows(&variants).is_empty());
    let custom = child(
        &mut registry,
        "r/x:c",
        oci_config(
            &[],
            &["./serve.sh"],
            Some(json!({"schemaVersion": 1, "variant": {"key": "c"}})),
        ),
        None,
    );
    let env = child(
        &mut registry,
        "r/x:e",
        oci_config(
            &[],
            ENV,
            Some(json!({"schemaVersion": 1, "variant": {"key": "e"}})),
        ),
        None,
    );
    let (variants, _, errors) = check_variants(vec![custom, env]);
    assert!(errors.is_empty(), "{errors:?}");
    assert_eq!(mixed_kinds(&variants), None);
    assert_eq!(unschedulable(&[]), None);
}
