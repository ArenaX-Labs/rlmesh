//! `rlmesh.toml`: a version's builds and its `dev.rlmesh.package` label,
//! written once in TOML instead of as JSON in a Dockerfile.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde_json::{Map, Value};

use crate::variant::{
    ComputeBlocks, DEFAULT_VARIANT_KEY, VERSION_PACKAGE_KEYS, parse_compute_blocks,
};

/// The file `rlmesh registry publish` reads when given no SOURCE.
pub const FILE_NAME: &str = "rlmesh.toml";

const BUILD_KEYS: [&str; 4] = ["dockerfile", "target", "context", "build_args"];
const VARIANT_KEYS: [&str; 8] = [
    "dockerfile",
    "target",
    "context",
    "build_args",
    "accel",
    "facets",
    "priority",
    "package",
];
const PROFILE_KEYS: [&str; 6] = ["default", "accel", "facets", "envVars", "gpu", "resources"];

/// A parsed `rlmesh.toml`.
#[derive(Debug, Clone, PartialEq)]
pub struct Manifest {
    /// The builds, in priority order; the first is the version's default.
    pub variants: Vec<VariantBuild>,
    /// The version-level package keys (see [`VERSION_PACKAGE_KEYS`]) set at the top
    /// level, for the index annotation; empty when none are.
    pub version: Map<String, Value>,
}

/// One variant: how to build it and the label it carries.
#[derive(Debug, Clone, PartialEq)]
pub struct VariantBuild {
    pub key: String,
    /// Resolved against the manifest's directory.
    pub dockerfile: PathBuf,
    /// The Dockerfile stage to build (`--target`); its last stage when unset.
    pub target: Option<String>,
    /// Resolved against the manifest's directory.
    pub context: PathBuf,
    pub build_args: BTreeMap<String, String>,
    /// The full `dev.rlmesh.package` label.
    pub label: Map<String, Value>,
    /// The label's `variant` and `profiles` blocks as parsed.
    pub blocks: ComputeBlocks,
}

/// Read and check the manifest at `path` (`-` reads stdin, relative to the
/// current directory).
pub fn load(path: &Path) -> Result<(Manifest, Vec<String>)> {
    let (raw, dir) = if path == Path::new("-") {
        let mut raw = String::new();
        std::io::Read::read_to_string(&mut std::io::stdin(), &mut raw)
            .context("reading the manifest from stdin")?;
        (raw, PathBuf::new())
    } else {
        let raw =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let dir = path.parent().map_or_else(PathBuf::new, Path::to_path_buf);
        (raw, dir)
    };
    let origin = if path == Path::new("-") {
        "stdin".to_owned()
    } else {
        path.display().to_string()
    };
    parse(&raw, &dir, &origin)
}

/// Parse a manifest whose relative paths resolve against `dir`; `origin`
/// prefixes every message.
pub fn parse(raw: &str, dir: &Path, origin: &str) -> Result<(Manifest, Vec<String>)> {
    let table: toml::Table =
        toml::from_str(raw).with_context(|| format!("{origin} is not valid TOML"))?;
    let mut errors = Vec::new();
    let mut warnings = Vec::new();

    let mut package = Map::new();
    let mut build = toml::Table::new();
    let mut variants = None;
    let mut profiles = None;
    let mut top_accel = None;
    for (key, value) in table {
        match key.as_str() {
            "variant" => variants = Some(value),
            "profile" => profiles = Some(value),
            "accel" => top_accel = Some(value),
            "profiles" => {
                errors.push("profiles: write each profile as a [profile.KEY] table".to_owned())
            }
            "schemaVersion" if value.as_integer() != Some(1) => {
                errors.push(format!(
                    "schemaVersion {value} is not the supported version 1"
                ));
            }
            key if BUILD_KEYS.contains(&key) => {
                build.insert(key.to_owned(), value);
            }
            _ => {
                package.insert(key, json(value));
            }
        }
    }
    package.insert("schemaVersion".to_owned(), Value::from(1));
    let defaults = Build::parse("", &build, None, dir, &mut errors);

    let profiles = match profiles {
        None => Vec::new(),
        Some(toml::Value::Table(profiles)) => profiles
            .into_iter()
            .map(|(key, value)| profile(&key, value, &mut errors))
            .collect(),
        Some(_) => {
            errors.push("profile: write each profile as a [profile.KEY] table".to_owned());
            Vec::new()
        }
    };

    let undeclared = variants.is_none() && top_accel.is_none();
    let tables: Vec<(String, toml::Table)> = match variants {
        None => {
            let mut table = toml::Table::new();
            if let Some(accel) = top_accel.take() {
                table.insert("accel".to_owned(), accel);
            }
            vec![(DEFAULT_VARIANT_KEY.to_owned(), table)]
        }
        Some(toml::Value::Table(variants)) if !variants.is_empty() => variants
            .into_iter()
            .filter_map(|(key, value)| match value {
                toml::Value::Table(table) => Some((key, table)),
                _ => {
                    errors.push(format!(
                        "variant.{key}: write it as a [variant.{key}] table"
                    ));
                    None
                }
            })
            .collect(),
        Some(_) => {
            errors.push("variant: write each variant as a [variant.KEY] table".to_owned());
            Vec::new()
        }
    };
    if top_accel.is_some() {
        errors.push(
            "accel: with [variant.*] tables, each variant sets its own accel.* keys".to_owned(),
        );
    }

    let mut built = Vec::new();
    for (key, mut table) in tables {
        let at = format!("variant.{key}");
        for field in table.keys().filter(|f| !VARIANT_KEYS.contains(&f.as_str())) {
            errors.push(format!("{at}: unknown key {field:?}"));
        }
        let build = Build::parse(&at, &table, Some(&defaults), dir, &mut errors);
        let mut label = package.clone();
        if let Some(overrides) = table.remove("package") {
            match json(overrides) {
                Value::Object(overrides) => {
                    for (name, value) in overrides {
                        if VERSION_PACKAGE_KEYS.contains(&name.as_str()) {
                            errors.push(format!(
                                "{at}.package: {name} is the whole version's, so it is set \
                                 once at the top level"
                            ));
                        } else if matches!(name.as_str(), "variant" | "profiles" | "schemaVersion")
                        {
                            errors.push(format!("{at}.package: {name} cannot be overridden"));
                        } else {
                            label.insert(name, value);
                        }
                    }
                }
                _ => errors.push(format!("{at}.package: write it as a [{at}.package] table")),
            }
        }
        let mut variant = Map::new();
        variant.insert("key".to_owned(), Value::from(key.clone()));
        for field in ["facets", "priority"] {
            if let Some(value) = table.remove(field) {
                variant.insert(field.to_owned(), json(value));
            }
        }
        if let Some(accel) = table.remove("accel") {
            variant.insert("requires".to_owned(), requires(&at, accel, &mut errors));
        }
        if !undeclared {
            label.insert("variant".to_owned(), Value::Object(variant));
        }
        if !profiles.is_empty() {
            label.insert("profiles".to_owned(), Value::Array(profiles.clone()));
        }

        let (blocks, report) = parse_compute_blocks(&label);
        let said = |list: &mut Vec<String>, message: String| {
            let message = match message.strip_prefix("variant: ") {
                Some(rest) => format!("{at}: {rest}"),
                None => message,
            };
            if !list.contains(&message) {
                list.push(message);
            }
        };
        for message in report.failed {
            said(&mut errors, message);
        }
        for message in report.warnings {
            said(&mut warnings, message);
        }
        built.push(VariantBuild {
            key,
            dockerfile: build.dockerfile,
            target: build.target,
            context: build.context,
            build_args: build.args,
            label,
            blocks,
        });
    }

    if !errors.is_empty() {
        bail!(
            "{origin} has {} problem{}:\n{}",
            errors.len(),
            if errors.len() == 1 { "" } else { "s" },
            errors
                .iter()
                .map(|error| format!("  - {error}"))
                .collect::<Vec<_>>()
                .join("\n")
        );
    }
    let version = package
        .iter()
        .filter(|(key, _)| VERSION_PACKAGE_KEYS.contains(&key.as_str()))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    let warnings = warnings
        .into_iter()
        .map(|warning| format!("{origin}: {warning}"))
        .collect();
    Ok((
        Manifest {
            variants: built,
            version,
        },
        warnings,
    ))
}

struct Build {
    dockerfile: PathBuf,
    target: Option<String>,
    context: PathBuf,
    args: BTreeMap<String, String>,
}

impl Build {
    fn parse(
        at: &str,
        table: &toml::Table,
        defaults: Option<&Build>,
        dir: &Path,
        errors: &mut Vec<String>,
    ) -> Build {
        let name = |field: &str| {
            if at.is_empty() {
                field.to_owned()
            } else {
                format!("{at}.{field}")
            }
        };
        let path = |field: &str, errors: &mut Vec<String>| match table.get(field) {
            None => None,
            Some(toml::Value::String(path)) if !path.is_empty() => Some(dir.join(path)),
            Some(_) => {
                errors.push(format!("{}: must be a path", name(field)));
                None
            }
        };
        let dockerfile = path("dockerfile", errors)
            .or_else(|| defaults.map(|d| d.dockerfile.clone()))
            .unwrap_or_else(|| dir.join("Dockerfile"));
        let target = match table.get("target") {
            None => defaults.and_then(|d| d.target.clone()),
            Some(toml::Value::String(stage)) if !stage.is_empty() => Some(stage.clone()),
            Some(_) => {
                errors.push(format!("{}: must be a stage name", name("target")));
                None
            }
        };
        let context = path("context", errors)
            .or_else(|| defaults.map(|d| d.context.clone()))
            .unwrap_or_else(|| {
                if dir.as_os_str().is_empty() {
                    PathBuf::from(".")
                } else {
                    dir.to_path_buf()
                }
            });
        let mut args = defaults.map(|d| d.args.clone()).unwrap_or_default();
        match table.get("build_args") {
            None => {}
            Some(toml::Value::Table(values)) => {
                for (key, value) in values {
                    match value {
                        toml::Value::String(value) => {
                            args.insert(key.clone(), value.clone());
                        }
                        _ => errors.push(format!("{}.{key}: must be a string", name("build_args"))),
                    }
                }
            }
            Some(_) => errors.push(format!("{}: must be a table", name("build_args"))),
        }
        Build {
            dockerfile,
            target,
            context,
            args,
        }
    }
}

fn profile(key: &str, value: toml::Value, errors: &mut Vec<String>) -> Value {
    let at = format!("profile.{key}");
    let toml::Value::Table(table) = value else {
        errors.push(format!("{at}: write it as a [{at}] table"));
        return Value::Null;
    };
    let mut entry = Map::new();
    entry.insert("key".to_owned(), Value::from(key));
    for (field, value) in table {
        match field.as_str() {
            "accel" => {
                entry.insert("requires".to_owned(), requires(&at, value, errors));
            }
            field if PROFILE_KEYS.contains(&field) => {
                entry.insert(field.to_owned(), json(value));
            }
            _ => errors.push(format!("{at}: unknown key {field:?}")),
        }
    }
    Value::Object(entry)
}

fn requires(at: &str, accel: toml::Value, errors: &mut Vec<String>) -> Value {
    let toml::Value::Table(accel) = accel else {
        errors.push(format!(
            "{at}.accel: write requirements as accel.KEY = VALUE (e.g. accel.vendor = \"nvidia\")"
        ));
        return Value::Object(Map::new());
    };
    Value::Object(
        accel
            .into_iter()
            .map(|(key, value)| (format!("accel.{key}"), json(value)))
            .collect(),
    )
}

fn json(value: toml::Value) -> Value {
    match value {
        toml::Value::String(s) => Value::from(s),
        toml::Value::Integer(i) => Value::from(i),
        toml::Value::Float(f) => Value::from(f),
        toml::Value::Boolean(b) => Value::from(b),
        toml::Value::Datetime(d) => Value::from(d.to_string()),
        toml::Value::Array(items) => Value::Array(items.into_iter().map(json).collect()),
        toml::Value::Table(table) => {
            Value::Object(table.into_iter().map(|(k, v)| (k, json(v))).collect())
        }
    }
}

#[cfg(test)]
mod tests;
