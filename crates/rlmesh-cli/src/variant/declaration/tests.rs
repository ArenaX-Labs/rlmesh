use super::*;
use crate::variant::testing::*;
use serde_json::json;

#[test]
fn structure_table() {
    let long = "a".repeat(33);
    let cases: Vec<(&str, Value, Vec<&str>, Vec<&str>)> = vec![
        (
            "variant not an object",
            json!({"variant": "torch"}),
            vec!["variant: variant is not an object"],
            vec![],
        ),
        (
            "missing key",
            json!({"variant": {"facets": {"framework": "jax"}}}),
            vec!["variant: variant.key is required"],
            vec![],
        ),
        (
            "bad key, facets, priority, unknown field",
            json!({"variant": {"key": "Torch_CUDA", "facets": {"accel": "nvidia", "render": "x",
                "framework": "Torch", "gpu": "a100"}, "priority": 2000, "tier": "a"}}),
            vec![
                "variant: key \"Torch_CUDA\" is not 1-32 lowercase",
                "facets.accel \"nvidia\" is not cpu, cuda or rocm",
                "facets.framework \"Torch\" is not a lowercase token",
                "unknown facet \"gpu\" (allowed: framework, accel, render)",
                "facets.render \"x\" is not osmesa, egl or none",
                "variant: priority 2000 is not an integer in [-1000, 1000]",
                "variant: unknown key \"tier\"",
            ],
            vec![],
        ),
        (
            "key too long",
            json!({"variant": {"key": long}}),
            vec!["is not 1-32 lowercase"],
            vec![],
        ),
        (
            "fractional priority",
            json!({"variant": {"key": "a", "priority": 1.5}}),
            vec!["priority 1.5 is not an integer"],
            vec![],
        ),
        (
            "priority as a string",
            json!({"variant": {"key": "a", "priority": "10"}}),
            vec!["priority \"10\" is not an integer"],
            vec![],
        ),
        (
            "priority at the lower bound",
            json!({"variant": {"key": "a", "priority": -1000}}),
            vec![],
            vec![],
        ),
        (
            "priority at the upper bound",
            json!({"variant": {"key": "a", "priority": 1000}}),
            vec![],
            vec![],
        ),
        (
            "priority just past the bounds",
            json!({"variant": {"key": "a", "priority": 1001}}),
            vec!["priority 1001 is not an integer in [-1000, 1000]"],
            vec![],
        ),
        (
            "priority at i64::MIN does not overflow",
            json!({"variant": {"key": "a", "priority": i64::MIN}}),
            vec!["priority -9223372036854775808 is not an integer in [-1000, 1000]"],
            vec![],
        ),
        (
            "priority at i64::MAX",
            json!({"variant": {"key": "a", "priority": i64::MAX}}),
            vec!["priority 9223372036854775807 is not an integer in [-1000, 1000]"],
            vec![],
        ),
        (
            "accel contradicts vendor",
            json!({"variant": {"key": "a", "facets": {"accel": "cuda"}, "requires": {"accel.vendor": "amd"}}}),
            vec!["facets.accel cuda contradicts requires accel.vendor amd"],
            vec![],
        ),
        (
            "accel without the vendor it implies",
            json!({"variant": {"key": "a", "facets": {"accel": "rocm"}, "requires": {}}}),
            vec!["facets.accel rocm contradicts requires accel.vendor (none)"],
            vec![],
        ),
        (
            "cpu accel with a vendor",
            json!({"variant": {"key": "a", "facets": {"accel": "cpu"}, "requires": {"accel.vendor": "nvidia"}}}),
            vec!["facets.accel cpu contradicts requires accel.vendor nvidia"],
            vec![],
        ),
        (
            "vram quantity",
            json!({"variant": {"key": "a", "requires": {"accel.vendor": "amd", "accel.vram": "192Gi"}}}),
            vec![],
            vec![],
        ),
        (
            "vram as a number",
            json!({"variant": {"key": "a", "requires": {"accel.vendor": "amd", "accel.vram": 16}}}),
            vec![
                "variant: requires accel.vram 16 is not a quantity string; write it as a \
                      quantity string, e.g. \"16Gi\"",
            ],
            vec![],
        ),
        (
            "profiles not a list",
            json!({"profiles": {"key": "egl"}}),
            vec!["profiles: profiles is not a list"],
            vec![],
        ),
        (
            "duplicate keys",
            json!({"profiles": [{"key": "egl", "default": true}, {"key": "egl"}]}),
            vec!["profiles: key \"egl\" appears more than once"],
            vec![],
        ),
        (
            "no default is allowed: the first is",
            json!({"profiles": [{"key": "osmesa"}, {"key": "egl"}]}),
            vec![],
            vec!["the first, osmesa, is the default"],
        ),
        (
            "two defaults",
            json!({"profiles": [{"key": "osmesa", "default": true}, {"key": "egl", "default": true}]}),
            vec!["osmesa, egl are all marked default; at most one may be"],
            vec![],
        ),
        (
            "entries, keys, defaults",
            json!({"profiles": [{"default": true}, "egl", {"key": "Bad"}, {"key": "ok", "default": "yes"}]}),
            vec![
                "profiles: profiles[0].key is required",
                "profiles: profiles[1] is not an object",
                "profiles: profiles[2].key \"Bad\" is not 1-32",
                "profiles: ok: default \"yes\" is not true or false",
            ],
            vec!["the first, ok, is the default"],
        ),
        (
            "envVars, gpu, requires, unknown field",
            json!({"profiles": [{"key": "egl", "default": true,
                "envVars": {"MUJOCO_GL": "egl", "1BAD": "x", "N": 3, "RLMESH_ADDRESS": "0.0.0.0:1"},
                "gpu": {"count": 9}, "requires": {"accel.cuda": ">=12"}, "resources": {"memory": "8Gi"},
                "type": "h100"}]}),
            vec![
                "profiles: egl: envVars N 3 is not a string",
                "profiles: egl: gpu.count 9 is not in [0, 8]",
                "profiles: egl: requires accel.cuda needs accel.vendor",
                "profiles: egl: unknown key \"type\"",
            ],
            vec![
                "profiles: egl: envVars name \"1BAD\" is not a portable",
                "profiles: egl: envVars sets RLMESH_ADDRESS",
            ],
        ),
    ];
    for (name, package, failed, warnings) in cases {
        let (_, report) = parse_compute_blocks(&object(package));
        assert_eq!(report.failed.len(), failed.len(), "{name}: {report:#?}");
        assert_eq!(report.warnings.len(), warnings.len(), "{name}: {report:#?}");
        for (message, needle) in report.failed.iter().zip(&failed) {
            assert!(
                message.contains(needle),
                "{name}: {needle:?} not in {message:?}"
            );
        }
        for (message, needle) in report.warnings.iter().zip(&warnings) {
            assert!(
                message.contains(needle),
                "{name}: {needle:?} not in {message:?}"
            );
        }
    }
}

#[test]
fn index_annotation_keys() {
    assert!(
        index_annotation_warnings(&object(json!({"schemaVersion": 1, "rev": 2, "name": "pi0",
        "description": "", "checkpoints": [], "compatibility": {}, "capabilities": [],
        "inputArtifacts": []})))
        .is_empty()
    );
    assert_eq!(
        index_annotation_warnings(&object(json!({"name": "pi0", "variant": {}, "tags": []}))),
        ["index annotation keys ignored (they belong on the child images): tags, variant"]
    );
}

#[test]
fn profile_gpu_and_env_vars_must_be_objects() {
    let mut report = CheckReport::default();
    assert_eq!(parse_gpu("p:", &json!(1), &mut report), None);
    assert_eq!(parse_gpu("p:", &json!({}), &mut report), None);
    assert_eq!(parse_gpu("p:", &json!({"count": -1}), &mut report), None);
    assert_eq!(parse_gpu("p:", &json!({"count": 2}), &mut report), Some(2));
    assert_eq!(
        parse_gpu("p:", &json!({"count": MAX_PROFILE_GPUS}), &mut report),
        Some(MAX_PROFILE_GPUS)
    );
    assert!(parse_env_vars("p:", &json!(["MUJOCO_GL=egl"]), &mut report).is_empty());
    assert_eq!(
        parse_env_vars("p:", &json!({"MUJOCO_GL": "egl"}), &mut report),
        BTreeMap::from([("MUJOCO_GL".to_owned(), "egl".to_owned())])
    );
    assert_eq!(
        report.failed,
        [
            "p: gpu is not an object",
            "p: gpu has no count",
            "p: gpu.count -1 is not in [0, 8]",
            "p: envVars is not an object of strings",
        ]
    );
    assert!(report.warnings.is_empty(), "{report:#?}");
}
