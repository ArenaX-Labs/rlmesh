//! Checking the children as one version: each package label, the set's row keys
//! and kinds, and the index annotation.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Context, Result, bail};
use serde_json::{Map, Value};

use super::media::OCI_INDEX;
use super::source::Child;
use crate::image_check::{
    self, CheckReport, DESCRIBE_LABEL, ImageConfig, Kind, PACKAGE_LABEL, parse_serve_command,
};
use crate::variant::{self, ComputeBlocks, Requires};

/// A child with its package label read.
#[derive(Debug, Clone)]
pub(crate) struct VariantImage {
    pub child: Child,
    pub key: String,
    pub kind: Option<Kind>,
    pub blocks: ComputeBlocks,
    /// The requires the metadata records for the base row: declared, or inferred
    /// from the image's markers.
    pub requires: Requires,
    pub requires_inferred: bool,
    pub facets: BTreeMap<String, String>,
    /// The row keys the parser derives (one per profile).
    pub rows: Vec<String>,
}

impl VariantImage {
    pub(super) fn selectable(&self) -> bool {
        self.child.selectable()
    }
}

fn image_kind(config: &ImageConfig) -> Option<Kind> {
    config
        .labels
        .get(DESCRIBE_LABEL)
        .and_then(|raw| image_check::parse_describe_label(raw).ok())
        .and_then(|label| label.kind)
        .or_else(|| parse_serve_command(config).kind())
}

/// The version's default row: the first `linux/amd64` child, at its default
/// profile, as `(variant index, row index)`.
pub(crate) fn default_row(variants: &[VariantImage]) -> Option<(usize, usize)> {
    variants
        .iter()
        .position(VariantImage::selectable)
        .map(|index| (index, variants[index].blocks.default_profile().unwrap_or(0)))
}

/// Read and check each child's package label, and the set as a whole: every
/// child needs a label with a `variant.key` (a lone child may leave it out, and
/// is keyed `default`), its declaration must pass the validation checks, row
/// keys are unique, kinds agree, and at least one child is `linux/amd64`.
pub(crate) fn check_variants(
    children: Vec<Child>,
) -> (Vec<VariantImage>, Vec<String>, Vec<String>) {
    let mut variants = Vec::new();
    let mut warnings = Vec::new();
    let mut errors = Vec::new();
    let lone = children.len() == 1;
    for child in children {
        variants.extend(check_child(child, lone, &mut warnings, &mut errors));
    }
    errors.extend(duplicate_keys(&variants));
    errors.extend(colliding_rows(&variants));
    errors.extend(mixed_kinds(&variants));
    errors.extend(unschedulable(&variants));
    (variants, warnings, errors)
}

fn check_child(
    child: Child,
    lone: bool,
    warnings: &mut Vec<String>,
    errors: &mut Vec<String>,
) -> Option<VariantImage> {
    let source = child.source.clone();
    let package = match package_object(&child) {
        Ok(package) => package,
        Err(error) => {
            errors.push(error);
            return None;
        }
    };
    errors.extend(unsupported_schema_version(&source, &package));
    let report: CheckReport = variant::check_variant(&child.config);
    errors.extend(report.failed.iter().map(|m| format!("{source}: {m}")));
    warnings.extend(report.warnings.iter().map(|m| format!("{source}: {m}")));
    let (blocks, _) = variant::parse_compute_blocks(&package);
    let key = match blocks.variant.as_ref().map(|v| v.key.clone()) {
        Some(Some(key)) => key,
        Some(None) => return None,
        None if lone => variant::DEFAULT_VARIANT_KEY.to_owned(),
        None => {
            errors.extend(missing_variant_block(&source, &blocks));
            return None;
        }
    };
    let kind = image_kind(&child.config);
    warnings.extend(unknown_kind(&source, kind));
    warnings.extend(excluded_platform(&child));
    Some(variant_image(child, key, kind, blocks))
}

fn package_object(child: &Child) -> Result<Map<String, Value>, String> {
    let source = &child.source;
    let Some(raw) = child
        .config
        .labels
        .get(PACKAGE_LABEL)
        .filter(|raw| !raw.trim().is_empty())
    else {
        return Err(format!(
            "{source}: no {PACKAGE_LABEL} label; each child needs one declaring its \
             variant.key"
        ));
    };
    match serde_json::from_str(raw) {
        Ok(Value::Object(package)) => Ok(package),
        Ok(_) => Err(format!("{source}: {PACKAGE_LABEL} must be a JSON object")),
        Err(err) => Err(format!(
            "{source}: {PACKAGE_LABEL} is not valid JSON: {err}"
        )),
    }
}

fn unsupported_schema_version(source: &str, package: &Map<String, Value>) -> Option<String> {
    (package.get("schemaVersion").and_then(Value::as_u64) != Some(1)).then(|| {
        format!(
            "{source}: {PACKAGE_LABEL} schemaVersion {} is not the supported version 1",
            package.get("schemaVersion").unwrap_or(&Value::Null)
        )
    })
}

fn missing_variant_block(source: &str, blocks: &ComputeBlocks) -> Option<String> {
    blocks.variant.is_none().then(|| {
        format!(
            "{source}: {PACKAGE_LABEL} declares no variant block; each child of a \
             version is addressed by its variant.key"
        )
    })
}

fn unknown_kind(source: &str, kind: Option<Kind>) -> Option<String> {
    kind.is_none().then(|| {
        format!(
            "{source}: kind unknown (no {DESCRIBE_LABEL} label and the command does not \
             run -m rlmesh.serve); the managed platform checks it when you onboard the image"
        )
    })
}

fn excluded_platform(child: &Child) -> Option<String> {
    (!child.selectable()).then(|| {
        format!(
            "{}: {} image; recorded with status excluded and never selected, since \
             the fleet runs linux/amd64",
            child.source, child.platform
        )
    })
}

fn variant_image(
    child: Child,
    key: String,
    kind: Option<Kind>,
    blocks: ComputeBlocks,
) -> VariantImage {
    let inferred = variant::infer(&child.config);
    let (requires, facets) = variant::effective(&blocks, &inferred);
    let requires_inferred = blocks
        .variant
        .as_ref()
        .is_none_or(|variant| variant.requires.is_none());
    let rows = blocks.row_keys(&key);
    VariantImage {
        child,
        key,
        kind,
        blocks,
        requires,
        requires_inferred,
        facets,
        rows,
    }
}

fn duplicate_keys(variants: &[VariantImage]) -> Vec<String> {
    let mut by_key: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for variant in variants {
        by_key
            .entry(&variant.key)
            .or_default()
            .push(&variant.child.source);
    }
    by_key
        .iter()
        .filter(|(_, sources)| sources.len() > 1)
        .map(|(key, sources)| {
            format!(
                "variant.key {key:?} is declared by {}; keys must be unique within a version",
                sources.join(" and ")
            )
        })
        .collect()
}

fn colliding_rows(variants: &[VariantImage]) -> Vec<String> {
    let mut by_row: BTreeMap<&str, Vec<&VariantImage>> = BTreeMap::new();
    for variant in variants {
        for row in &variant.rows {
            by_row.entry(row).or_default().push(variant);
        }
    }
    by_row
        .iter()
        .filter_map(|(row, owners)| {
            let keys: BTreeSet<&str> = owners.iter().map(|v| v.key.as_str()).collect();
            (owners.len() > 1 && keys.len() > 1).then(|| {
                format!(
                    "row key {row:?} is derived by {}; rows are <variant.key>-<profile.key>, so \
                     rename a key",
                    owners
                        .iter()
                        .map(|v| v.child.source.as_str())
                        .collect::<Vec<_>>()
                        .join(" and ")
                )
            })
        })
        .collect()
}

fn mixed_kinds(variants: &[VariantImage]) -> Option<String> {
    let mut by_kind: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for variant in variants {
        if let Some(kind) = variant.kind {
            by_kind
                .entry(kind.name())
                .or_default()
                .push(&variant.child.source);
        }
    }
    (by_kind.len() > 1).then(|| {
        format!(
            "mixed kinds: {}; every variant of a version serves the same kind",
            by_kind
                .iter()
                .map(|(kind, sources)| format!("{kind} ({})", sources.join(", ")))
                .collect::<Vec<_>>()
                .join(" vs ")
        )
    })
}

fn unschedulable(variants: &[VariantImage]) -> Option<String> {
    (!variants.is_empty() && default_row(variants).is_none())
        .then(|| "no child is linux/amd64, so nothing in this version can be scheduled".to_owned())
}

/// Read `--index-package`: a JSON object of version-level package data.
pub(crate) fn index_package(raw: &str, origin: &str) -> Result<(String, Vec<String>)> {
    let mut value: Value =
        serde_json::from_str(raw).with_context(|| format!("{origin} is not valid JSON"))?;
    let Value::Object(package) = &mut value else {
        bail!("{origin} must be a JSON object");
    };
    match package.get("schemaVersion") {
        None => {
            package.insert("schemaVersion".to_owned(), Value::from(1));
        }
        Some(version) if version.as_u64() == Some(1) => {}
        Some(version) => bail!("{origin} schemaVersion {version} is not the supported version 1"),
    }
    let warnings = variant::index_annotation_warnings(package)
        .into_iter()
        .map(|warning| format!("{origin}: {warning}"))
        .collect();
    Ok((serde_json::to_string(&value)?, warnings))
}

/// Warn for each child that sets a version-level key differently from the index
/// annotation, which wins on the platform.
pub(super) fn index_disagreements(annotation: &str, variants: &[VariantImage]) -> Vec<String> {
    let Ok(Value::Object(index)) = serde_json::from_str::<Value>(annotation) else {
        return Vec::new();
    };
    variants
        .iter()
        .filter_map(|variant| {
            let child = variant::package_object(&variant.child.config)?;
            let differs: Vec<&str> = variant::VERSION_PACKAGE_KEYS
                .iter()
                .copied()
                .filter(|key| matches!((child.get(*key), index.get(*key)), (Some(a), Some(b)) if a != b))
                .collect();
            (!differs.is_empty()).then(|| {
                format!(
                    "{}: sets {} differently from the index annotation, which wins",
                    variant.child.source,
                    differs.join(", ")
                )
            })
        })
        .collect()
}

/// Why `index` would not carry the `--index-package` annotation, if it would
/// not: it is not an OCI image index (a Docker manifest list has no
/// annotations), or the annotation is missing from it.
pub(super) fn annotation_dropped(index: &Value) -> Option<String> {
    let media_type = index
        .get("mediaType")
        .and_then(Value::as_str)
        .unwrap_or("(no media type)");
    if media_type != OCI_INDEX {
        return Some(format!(
            "a {media_type}, not an OCI image index, so the --index-package annotation is \
             dropped; rebuild the sources with OCI media types (docker buildx build --push)"
        ));
    }
    let kept = index
        .get("annotations")
        .and_then(|annotations| annotations.get(PACKAGE_LABEL))
        .is_some();
    (!kept).then(|| format!("an index without the {PACKAGE_LABEL} annotation --index-package sets"))
}

#[cfg(test)]
mod tests;
