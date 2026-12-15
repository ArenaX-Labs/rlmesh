use super::*;
use serde_json::json;

fn ok(raw: &str) -> (Manifest, Vec<String>) {
    parse(raw, Path::new("app"), "rlmesh.toml").unwrap()
}

fn problems(raw: &str) -> String {
    format!(
        "{:#}",
        parse(raw, Path::new("app"), "rlmesh.toml").unwrap_err()
    )
}

const TWO: &str = r#"
name = "pi0 LIBERO"
tags = ["pi0"]
dockerfile = "Dockerfile.gpu"
build_args.PYTHON = "3.11"

[[checkpoints]]
name = "libero"
uri = "hf://model/acme/pi0-libero"
default = true

[variant.cuda12]
build_args.TORCH_INDEX = "https://download.pytorch.org/whl/cu126"
accel.vendor = "nvidia"
accel.compute = ">=8.0,<10.0"
accel.vram = "16Gi"
facets.framework = "torch"

[variant.cpu]
dockerfile = "Dockerfile.cpu"
priority = -5
package.tags = ["pi0", "cpu"]

[profile.osmesa]
default = true
envVars.MUJOCO_GL = "osmesa"

[profile.egl]
accel.vendor = "nvidia"
facets.render = "egl"
envVars.MUJOCO_GL = "egl"
gpu.count = 1
"#;

#[test]
fn each_variant_renders_the_label_a_hand_written_one_would_be() {
    let (manifest, warnings) = ok(TWO);
    assert!(warnings.is_empty(), "{warnings:?}");
    let keys: Vec<&str> = manifest.variants.iter().map(|v| v.key.as_str()).collect();
    assert_eq!(keys, ["cuda12", "cpu"], "table order is priority order");

    let profiles = json!([
        {"key": "osmesa", "default": true, "envVars": {"MUJOCO_GL": "osmesa"}},
        {"key": "egl", "requires": {"accel.vendor": "nvidia"}, "facets": {"render": "egl"},
         "envVars": {"MUJOCO_GL": "egl"}, "gpu": {"count": 1}}
    ]);
    let checkpoints =
        json!([{"name": "libero", "uri": "hf://model/acme/pi0-libero", "default": true}]);
    assert_eq!(
        Value::Object(manifest.variants[0].label.clone()),
        json!({
            "schemaVersion": 1, "name": "pi0 LIBERO", "tags": ["pi0"],
            "checkpoints": checkpoints,
            "variant": {"key": "cuda12", "facets": {"framework": "torch"},
                        "requires": {"accel.vendor": "nvidia", "accel.compute": ">=8.0,<10.0",
                                     "accel.vram": "16Gi"}},
            "profiles": profiles,
        })
    );
    assert_eq!(
        Value::Object(manifest.variants[1].label.clone()),
        json!({
            "schemaVersion": 1, "name": "pi0 LIBERO", "tags": ["pi0", "cpu"],
            "checkpoints": checkpoints,
            "variant": {"key": "cpu", "priority": -5},
            "profiles": profiles,
        })
    );
    assert_eq!(
        Value::Object(manifest.version),
        json!({"name": "pi0 LIBERO", "checkpoints": checkpoints})
    );
    assert_eq!(
        manifest.variants[0].blocks.row_keys("cuda12"),
        ["cuda12-osmesa", "cuda12-egl"]
    );
}

#[test]
fn build_keys_fall_back_to_the_top_level_and_resolve_against_its_directory() {
    let (manifest, _) = ok(TWO);
    let (cuda, cpu) = (&manifest.variants[0], &manifest.variants[1]);
    assert_eq!(cuda.dockerfile, Path::new("app/Dockerfile.gpu"));
    assert_eq!(cpu.dockerfile, Path::new("app/Dockerfile.cpu"));
    assert_eq!(cuda.context, Path::new("app"));
    assert_eq!(
        cuda.build_args,
        BTreeMap::from([
            ("PYTHON".to_owned(), "3.11".to_owned()),
            (
                "TORCH_INDEX".to_owned(),
                "https://download.pytorch.org/whl/cu126".to_owned()
            ),
        ])
    );
    assert_eq!(
        cpu.build_args,
        BTreeMap::from([("PYTHON".to_owned(), "3.11".to_owned())])
    );
}

#[test]
fn checkpoints_carry_their_entrypoint() {
    let (manifest, _) = ok(r#"
name = "openpi"

[[checkpoints]]
name = "pi05-libero"
uri = "hf://model/acme/pi05-libero"
default = true
entrypoint = "libero.main:OpenPILibero"
params.config = "pi05_libero"
"#);
    assert_eq!(
        manifest.version["checkpoints"],
        json!([{
            "name": "pi05-libero", "uri": "hf://model/acme/pi05-libero", "default": true,
            "entrypoint": "libero.main:OpenPILibero", "params": {"config": "pi05_libero"},
        }])
    );
}

#[test]
fn a_target_picks_the_stage_and_falls_back_to_the_top_level() {
    let (manifest, _) = ok(r#"
name = "chrono"
target = "terrain"

[variant.terrain]

[variant.blind]
target = "blind"
"#);
    let targets: Vec<Option<&str>> = manifest
        .variants
        .iter()
        .map(|v| v.target.as_deref())
        .collect();
    assert_eq!(targets, [Some("terrain"), Some("blind")]);
    assert_eq!(ok("name = \"pi0\"\n").0.variants[0].target, None);
    assert!(problems("name = \"pi0\"\ntarget = \"\"\n").contains("target: must be a stage name"));
}

#[test]
fn a_file_without_variants_is_one_default_build() {
    let (manifest, _) = ok("name = \"pi0\"\naccel.vendor = \"nvidia\"\naccel.vram = \"24Gi\"\n");
    assert_eq!(manifest.variants.len(), 1);
    let only = &manifest.variants[0];
    assert_eq!(only.key, "default");
    assert_eq!(only.dockerfile, Path::new("app/Dockerfile"));
    assert_eq!(
        only.label["variant"],
        json!({"key": "default", "requires": {"accel.vendor": "nvidia", "accel.vram": "24Gi"}})
    );

    let (manifest, _) = ok("");
    assert_eq!(
        Value::Object(manifest.variants[0].label.clone()),
        json!({"schemaVersion": 1})
    );
    assert!(manifest.version.is_empty());
}

#[test]
fn a_single_build_without_requirements_keeps_bare_profile_rows() {
    let (manifest, _) = ok("[profile.osmesa]\ndefault = true\n[profile.egl]\ngpu.count = 1\n");
    let only = &manifest.variants[0];
    assert_eq!(only.key, "default");
    assert!(!only.label.contains_key("variant"), "{:?}", only.label);
    assert_eq!(only.blocks.row_keys(&only.key), ["osmesa", "egl"]);
}

#[test]
fn every_problem_is_reported_against_its_toml_path() {
    let message = problems(
        r#"
accel.vendor = "nvidia"
[variant.cuda12]
accel.vendor = "nvidia"
accel.cuda = "12.4 or newer"
accel.vram = "16GB"
dockerfil = "Dockerfile"
package.name = "other"
[variant.Bad]
[profile.egl]
envVars.MUJOCO_GL = "egl"
gpus = 1
"#,
    );
    for expected in [
        "accel: with [variant.*] tables",
        "variant.cuda12: unknown key \"dockerfil\"",
        "variant.cuda12: requires accel.cuda",
        "variant.cuda12: requires accel.vram",
        "variant.cuda12.package: name is the whole version's",
        "variant.Bad: key \"Bad\" is not 1-32 lowercase",
        "profile.egl: unknown key \"gpus\"",
    ] {
        assert!(
            message.contains(expected),
            "{expected:?} not in:\n{message}"
        );
    }
    assert!(
        message.starts_with("rlmesh.toml has 7 problems"),
        "{message}"
    );
}

#[test]
fn a_profile_problem_is_said_once_not_per_variant() {
    let message = problems(
        "[variant.a]\n[variant.b]\n[profile.x]\ndefault = true\n[profile.y]\ndefault = true\n",
    );
    assert_eq!(
        message.matches("are all marked default").count(),
        1,
        "{message}"
    );
}

#[test]
fn hand_written_label_blocks_are_refused_for_their_tables() {
    let message = problems("profiles = []\nvariant = \"cpu\"\nschemaVersion = 2\n");
    assert!(message.contains("[profile.KEY]"), "{message}");
    assert!(message.contains("[variant.KEY]"), "{message}");
    assert!(message.contains("schemaVersion 2"), "{message}");
}
