use super::*;
use crate::variant::testing::*;
use crate::variant::{check_variant, effective, format_requires, parse_compute_blocks};
use serde_json::json;

#[test]
fn inference_table() {
    let cases: Vec<(&str, ImageConfig, Option<&str>, &str, &str)> = vec![
        (
            "CUDA_VERSION",
            image(&["CUDA_VERSION=12.4.1"], None),
            Some("cuda"),
            "accel.cuda>=12.4, accel.vendor=nvidia",
            "cuda12",
        ),
        (
            "CUDA_VERSION wins over NVIDIA_REQUIRE_CUDA",
            image(
                &["CUDA_VERSION=12.4.1", "NVIDIA_REQUIRE_CUDA=cuda>=12.2"],
                None,
            ),
            Some("cuda"),
            "accel.cuda>=12.4, accel.vendor=nvidia",
            "cuda12",
        ),
        (
            "NVIDIA_REQUIRE_CUDA",
            image(
                &["NVIDIA_REQUIRE_CUDA=brand=tesla,driver>=470 cuda>=11.8"],
                None,
            ),
            Some("cuda"),
            "accel.cuda>=11.8, accel.vendor=nvidia",
            "cuda11",
        ),
        (
            "ROCM_VERSION",
            image(&["ROCM_VERSION=6.2.1"], None),
            Some("rocm"),
            "accel.vendor=amd",
            "rocm6",
        ),
        (
            "torch +cu121",
            with_torch(image(&[], None), json!({"torch": "2.3.0+cu121"})),
            Some("cuda"),
            "accel.cuda>=12.1, accel.vendor=nvidia",
            "cuda12",
        ),
        (
            "torch +cu118",
            with_torch(image(&[], None), json!({"Torch": "2.1.0+cu118"})),
            Some("cuda"),
            "accel.cuda>=11.8, accel.vendor=nvidia",
            "cuda11",
        ),
        (
            "torch +rocm6.0",
            with_torch(image(&[], None), json!({"torch": "2.3.0+rocm6.0"})),
            Some("rocm"),
            "accel.vendor=amd",
            "rocm6",
        ),
        (
            "torch +cpu",
            with_torch(image(&[], None), json!({"torch": "2.3.0+cpu"})),
            Some("cpu"),
            "",
            "cpu",
        ),
        (
            "nothing",
            image(&["PATH=/bin"], None),
            Some("cpu"),
            "",
            "cpu",
        ),
        (
            "both markers",
            image(&["CUDA_VERSION=12.4", "ROCM_VERSION=6.2"], None),
            None,
            "",
            "default",
        ),
    ];
    for (name, config, accel, requires, stack) in cases {
        let inferred = infer(&config);
        assert_eq!(
            inferred.facets.get("accel").map(String::as_str),
            accel,
            "{name}"
        );
        assert_eq!(format_requires(&inferred.requires), requires, "{name}");
        assert_eq!(inferred.stack_key(), stack, "{name}");
    }
    let inferred = infer(&with_torch(
        image(&["ROCM_VERSION=6.2"], None),
        json!({"jaxlib": "0.4.30", "torch": "2.3.0+cu121"}),
    ));
    assert_eq!(inferred.facets["accel"], "rocm");
    assert_eq!(inferred.facets["framework"], "torch");
    assert_eq!(inferred.evidence, "ROCM_VERSION=6.2");
}

#[test]
fn declarations_are_checked_against_the_markers() {
    let variant = |requires: Value, facets: Value| json!({"schemaVersion": 1, "variant": {"key": "v", "requires": requires, "facets": facets}});
    let cuda = |package: Value| image(&["CUDA_VERSION=12.4.1"], Some(package));
    let report = check_variant(&cuda(variant(
        json!({"accel.vendor": "nvidia", "accel.cuda": "12.4"}),
        json!({}),
    )));
    assert_buckets(&report, &[], &[]);
    let report = check_variant(&cuda(variant(
        json!({"accel.vendor": "nvidia", "accel.cuda": ">=12.2"}),
        json!({}),
    )));
    assert_buckets(
        &report,
        &[],
        &["accel.cuda>=12.2 admits drivers older than the image's CUDA 12.4 runtime needs"],
    );
    let report = check_variant(&cuda(variant(
        json!({"accel.vendor": "nvidia", "accel.cuda": "<12"}),
        json!({}),
    )));
    assert_buckets(
        &report,
        &[],
        &["accel.cuda<12 admits no driver that can run the image's CUDA 12.4"],
    );
    for (constraint, warnings) in [
        (
            "<13",
            vec!["accel.cuda<13 admits drivers older than the image's CUDA 12.4 runtime needs"],
        ),
        ("<=12.6", vec!["accel.cuda<=12.6 admits drivers older"]),
        ("==12.4", vec![]),
        ("=12.4.0", vec![]),
        (">12.4", vec![]),
        (">=12.4,<13", vec![]),
        (">12.3", vec!["accel.cuda>12.3 admits drivers older"]),
        (
            "==12.2",
            vec!["accel.cuda==12.2 admits no driver that can run the image's CUDA 12.4"],
        ),
        (
            ">=12.2,<12.3",
            vec!["accel.cuda>=12.2,<12.3 admits no driver that can run"],
        ),
    ] {
        let report = check_variant(&cuda(variant(
            json!({"accel.vendor": "nvidia", "accel.cuda": constraint}),
            json!({}),
        )));
        assert_buckets(&report, &[], &warnings);
    }
    let report = check_variant(&cuda(variant(
        json!({"accel.vendor": "amd"}),
        json!({"accel": "rocm"}),
    )));
    assert_buckets(
        &report,
        &[],
        &[
            "requires accel.vendor amd but the image carries CUDA 12.4",
            "facets.accel rocm but the image is built on cuda",
        ],
    );
    let rocm = image(
        &["ROCM_VERSION=6.2"],
        Some(variant(json!({"accel.vendor": "nvidia"}), json!({}))),
    );
    assert_buckets(
        &check_variant(&rocm),
        &[],
        &["requires accel.vendor nvidia but the image carries ROCm 6.2"],
    );
    let jax = with_torch(
        cuda(variant(
            json!({"accel.vendor": "nvidia", "accel.cuda": ">=12.4"}),
            json!({"framework": "jax"}),
        )),
        json!({"torch": "2.3.0"}),
    );
    assert_buckets(
        &check_variant(&jax),
        &[],
        &["facets.framework jax is not among describe.runtime.framework_versions"],
    );
    let package = object(json!({"variant": {"key": "v", "facets": {"accel": "rocm"}}}));
    let (blocks, _) = parse_compute_blocks(&package);
    let (requires, facets) = effective(&blocks, &infer(&image(&["CUDA_VERSION=12.4.1"], None)));
    assert_eq!(format_requires(&requires), "accel.vendor=amd");
    assert_eq!(facets["accel"], "rocm");
}

#[test]
fn the_cuda_floor_is_the_first_whole_one() {
    for (value, floor) in [
        ("cuda>=12.4", Some("12.4")),
        (
            "brand=tesla,driver>=470 cuda>=11.8 brand=nvidia",
            Some("11.8"),
        ),
        ("cuda>=12 cuda>=11.8", Some("11.8")),
        ("cuda>=12.4rc1", Some("12.4")),
        ("cuda>=12.", None),
        ("driver>=470", None),
        ("", None),
    ] {
        assert_eq!(cuda_floor(value).as_deref(), floor, "{value:?}");
    }
}

#[test]
fn the_evidence_names_each_marker_read() {
    for (config, evidence) in [
        (
            image(&["NVIDIA_REQUIRE_CUDA=cuda>=11.8"], None),
            "NVIDIA_REQUIRE_CUDA cuda>=11.8",
        ),
        (
            image(&["CUDA_VERSION=12.4", "ROCM_VERSION=6.2"], None),
            "CUDA_VERSION=12.4, ROCM_VERSION=6.2, both CUDA and ROCm markers, so nothing",
        ),
        (
            with_torch(image(&[], None), json!({"torch": "2.3.0+cu121"})),
            "torch 2.3.0+cu121",
        ),
        (
            with_torch(image(&[], None), json!({"torch": "2.3.0+cu12x"})),
            "no CUDA or ROCm markers",
        ),
        (
            with_torch(image(&[], None), json!({"torch": "2.3.0"})),
            "no CUDA or ROCm markers",
        ),
    ] {
        assert_eq!(infer(&config).evidence, evidence);
    }
}
