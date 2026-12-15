//! What an image's CUDA/ROCm markers and describe label say about its
//! accelerator, and declarations those markers contradict.

use std::collections::BTreeMap;

use serde_json::Value;

use super::DEFAULT_VARIANT_KEY;
use super::constraint::{admits_below, caps_below, parse_constraint, parse_version};
use super::declaration::Variant;
use super::requires::{Requirement, Requires, requires_vendor};
use crate::image_check::{CheckReport, DESCRIBE_LABEL, ImageConfig};

/// What an image says about its accelerator without declaring it, read the way
/// the parser reads an undeclared image.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Inferred {
    /// `accel` (`cuda`, `rocm`, `cpu`; absent when the image carries both CUDA and
    /// ROCm markers) and `framework` (from the describe label).
    pub facets: BTreeMap<String, String>,
    pub requires: Requires,
    /// The CUDA toolkit found, as major.minor.
    pub cuda: Option<String>,
    /// The ROCm version found, as major.minor.
    pub rocm: Option<String>,
    /// What the inference was read from, for the report.
    pub evidence: String,
}

impl Inferred {
    /// The key an undeclared child of an index is named for when its platform has
    /// several: `cuda12`, `rocm6`, `cpu`, else `default`.
    pub fn stack_key(&self) -> String {
        let major = |version: &Option<String>| {
            version
                .as_deref()
                .and_then(|v| v.split('.').next())
                .unwrap_or_default()
                .to_owned()
        };
        match self.facets.get("accel").map(String::as_str) {
            Some("cuda") => format!("cuda{}", major(&self.cuda)),
            Some("rocm") => format!("rocm{}", major(&self.rocm)),
            Some("cpu") => "cpu".to_owned(),
            _ => DEFAULT_VARIANT_KEY.to_owned(),
        }
    }
}

fn major_minor(version: &str) -> Option<String> {
    let parts: Vec<&str> = version
        .trim()
        .trim_start_matches('v')
        .split('.')
        .take(2)
        .collect();
    parts
        .iter()
        .all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()))
        .then(|| parts.join("."))
}

fn framework_versions(config: &ImageConfig) -> BTreeMap<String, String> {
    config
        .labels
        .get(DESCRIBE_LABEL)
        .and_then(|raw| serde_json::from_str::<Value>(raw).ok())
        .and_then(|envelope| envelope.pointer("/runtime/framework_versions").cloned())
        .and_then(|versions| match versions {
            Value::Object(versions) => Some(versions),
            _ => None,
        })
        .map(|versions| {
            versions
                .into_iter()
                .filter_map(|(k, v)| v.as_str().map(|v| (k.to_lowercase(), v.to_owned())))
                .collect()
        })
        .unwrap_or_default()
}

const FRAMEWORK_PACKAGES: [(&str, &str); 4] = [
    ("torch", "torch"),
    ("jax", "jax"),
    ("jaxlib", "jax"),
    ("tensorflow", "tensorflow"),
];

/// Infer an image's accelerator from its markers: `CUDA_VERSION` (else the
/// `cuda>=X.Y` in `NVIDIA_REQUIRE_CUDA`) means NVIDIA with `accel.cuda>=X.Y`;
/// `ROCM_VERSION` means AMD; without either, a torch build tag in the describe
/// label (`2.3.0+cu121`, `+rocm6.0`) decides; else a CPU image.
pub fn infer(config: &ImageConfig) -> Inferred {
    let mut out = Inferred::default();
    let mut evidence = Vec::new();
    read_toolkit_markers(config, &mut out, &mut evidence);
    let versions = framework_versions(config);
    if let Some((_, framework)) = FRAMEWORK_PACKAGES
        .iter()
        .find(|(package, _)| versions.contains_key(*package))
    {
        out.facets
            .insert("framework".to_owned(), (*framework).to_owned());
    }
    if out.cuda.is_none()
        && out.rocm.is_none()
        && let Some(torch) = versions.get("torch")
    {
        read_torch_build_tag(torch, &mut out, &mut evidence);
    }
    derive_accel(&mut out, &mut evidence);
    out.evidence = evidence.join(", ");
    out
}

fn read_toolkit_markers(config: &ImageConfig, out: &mut Inferred, evidence: &mut Vec<String>) {
    let env = |key: &str| {
        config
            .env_value(key)
            .map(str::trim)
            .filter(|v| !v.is_empty())
    };
    if let Some(version) = env("CUDA_VERSION") {
        out.cuda = major_minor(version);
        evidence.push(format!("CUDA_VERSION={version}"));
    } else if let Some(floor) = env("NVIDIA_REQUIRE_CUDA").and_then(cuda_floor) {
        evidence.push(format!("NVIDIA_REQUIRE_CUDA cuda>={floor}"));
        out.cuda = Some(floor);
    }
    if let Some(version) = env("ROCM_VERSION") {
        out.rocm = major_minor(version);
        evidence.push(format!("ROCM_VERSION={version}"));
    }
}

fn cuda_floor(value: &str) -> Option<String> {
    value.match_indices("cuda>=").find_map(|(at, _)| {
        let rest = &value[at + "cuda>=".len()..];
        let end = rest
            .find(|c: char| !c.is_ascii_digit() && c != '.')
            .unwrap_or(rest.len());
        let mut parts = rest[..end].split('.');
        match (parts.next(), parts.next()) {
            (Some(major), Some(minor)) if !major.is_empty() && !minor.is_empty() => {
                let minor: String = minor.chars().take_while(char::is_ascii_digit).collect();
                Some(format!("{major}.{minor}"))
            }
            _ => None,
        }
    })
}

fn read_torch_build_tag(torch: &str, out: &mut Inferred, evidence: &mut Vec<String>) {
    let Some((_, tag)) = torch.rsplit_once('+') else {
        return;
    };
    let (stack, version) = if let Some(v) = tag.strip_prefix("cu") {
        ("cu", v)
    } else if let Some(v) = tag.strip_prefix("rocm") {
        ("rocm", v)
    } else {
        ("", "")
    };
    if version.is_empty() || !version.bytes().all(|b| b.is_ascii_digit() || b == b'.') {
        return;
    }
    let version = if stack == "cu" && version.len() >= 3 && !version.contains('.') {
        format!(
            "{}.{}",
            &version[..version.len() - 1],
            &version[version.len() - 1..]
        )
    } else {
        version.to_owned()
    };
    if stack == "cu" {
        out.cuda = major_minor(&version);
    } else if stack == "rocm" {
        out.rocm = major_minor(&version);
    }
    evidence.push(format!("torch {torch}"));
}

fn derive_accel(out: &mut Inferred, evidence: &mut Vec<String>) {
    match (&out.cuda, &out.rocm) {
        (Some(cuda), None) => {
            out.facets.insert("accel".to_owned(), "cuda".to_owned());
            out.requires.insert(
                "accel.vendor".to_owned(),
                Requirement::Vendor("nvidia".to_owned()),
            );
            if let Some(clauses) = parse_constraint(&format!(">={cuda}")) {
                out.requires
                    .insert("accel.cuda".to_owned(), Requirement::Version(clauses));
            }
        }
        (None, Some(_)) => {
            out.facets.insert("accel".to_owned(), "rocm".to_owned());
            out.requires.insert(
                "accel.vendor".to_owned(),
                Requirement::Vendor("amd".to_owned()),
            );
        }
        (None, None) => {
            out.facets.insert("accel".to_owned(), "cpu".to_owned());
            evidence.push("no CUDA or ROCm markers".to_owned());
        }
        (Some(_), Some(_)) => evidence.push("both CUDA and ROCm markers, so nothing".to_owned()),
    }
}

pub(super) fn marker_vendor_warning(
    scope: &str,
    vendor: &str,
    inferred: &Inferred,
    report: &mut CheckReport,
) {
    match (vendor, &inferred.cuda, &inferred.rocm) {
        ("nvidia", None, Some(rocm)) => report.warnings.push(format!(
            "{scope} requires accel.vendor nvidia but the image carries ROCm {rocm}"
        )),
        ("amd", Some(cuda), None) => report.warnings.push(format!(
            "{scope} requires accel.vendor amd but the image carries CUDA {cuda}"
        )),
        _ => {}
    }
}

/// `variant_requires_vs_env`: a declaration the image's own markers contradict.
pub(super) fn check_against_markers(
    variant: &Variant,
    config: &ImageConfig,
    inferred: &Inferred,
    report: &mut CheckReport,
) {
    let declared = variant.requires.clone().unwrap_or_default();
    if let Some(vendor) = requires_vendor(&declared) {
        marker_vendor_warning("variant:", vendor, inferred, report);
    }
    if let (Some(Requirement::Version(clauses)), Some(cuda)) =
        (declared.get("accel.cuda"), &inferred.cuda)
        && let Some(image) = parse_version(cuda)
    {
        let requirement = &declared["accel.cuda"];
        if caps_below(clauses, &image) {
            report.warnings.push(format!(
                "variant: requires accel.cuda{requirement} admits no driver that can run the \
                 image's CUDA {cuda} runtime"
            ));
        } else if admits_below(clauses, &image) {
            report.warnings.push(format!(
                "variant: requires accel.cuda{requirement} admits drivers older than the image's \
                 CUDA {cuda} runtime needs; declare \">={cuda}\""
            ));
        }
    }
    if let (Some(declared), Some(built)) =
        (variant.facets.get("accel"), inferred.facets.get("accel"))
        && built != "cpu"
        && declared != built
    {
        report.warnings.push(format!(
            "variant: facets.accel {declared} but the image is built on {built}"
        ));
    }
    if let Some(framework) = variant.facets.get("framework") {
        let versions = framework_versions(config);
        let named = FRAMEWORK_PACKAGES
            .iter()
            .any(|(package, facet)| facet == framework && versions.contains_key(*package));
        if !versions.is_empty() && !named && !versions.contains_key(framework) {
            report.warnings.push(format!(
                "variant: facets.framework {framework} is not among describe.runtime.framework_versions"
            ));
        }
    }
}

#[cfg(test)]
mod tests;
