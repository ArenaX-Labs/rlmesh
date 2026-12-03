//! Building `rlmesh.toml`'s variants with `docker buildx build`, each loaded
//! and described locally, then pushed under its own tag in the version's
//! repository with its rendered package label and its describe label.

use std::path::Path;
use std::process::{Command, Stdio};

use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Map, Value};

use crate::check::{describe_run_args, docker_inspect, run_describe};
use crate::image_check::{DESCRIBE_LABEL, PACKAGE_LABEL, parse_describe_label};
use crate::manifest::VariantBuild;

/// Builds variants; a test hands in a fake.
pub(crate) trait Builder {
    /// Builds and pushes by digest, returning the pushed digest.
    fn build(&self, args: &[String]) -> Result<String>;
    /// Builds into the local image store as the scratch `image`, returning its
    /// describe envelope; the scratch image is removed either way.
    fn describe(&self, args: &[String], image: &str) -> Result<String>;
}

/// The local tag a variant is built under to be described.
pub(crate) fn scratch_tag(key: &str) -> String {
    format!("rlmesh-publish-{}:describe-{key}", std::process::id())
}

/// `raw` if it is a describe envelope fit to label a build: a JSON object
/// whose `env_spec` and `model_spec` carry no error badge.
pub(crate) fn checked_envelope(raw: &str) -> Result<&str> {
    let envelope: Map<String, Value> = serde_json::from_str(raw).map_err(|_| {
        let start: String = raw.chars().take(80).collect();
        anyhow!("its describe envelope is not a JSON object (it starts {start:?})")
    })?;
    parse_describe_label(raw).map_err(anyhow::Error::msg)?;
    for key in ["env_spec", "model_spec"] {
        if let Some(badge) = envelope.get(key).and_then(|spec| spec.get("error")) {
            bail!(
                "its describe envelope's {key} carries an error ({badge}): the class could not be \
                 built while it was described, without network, in the image; bake the \
                 {DESCRIBE_LABEL} label into the image from a describe run where it builds"
            );
        }
    }
    Ok(raw)
}

/// The `docker buildx build` arguments that load `variant` into the local image
/// store as `name`, to be described before anything is pushed.
pub(crate) fn load_args(variant: &VariantBuild, name: &str) -> Vec<String> {
    let mut args = variant_args(variant);
    args.push("--output".to_owned());
    args.push(format!("type=docker,name={name}"));
    args.push(variant.context.display().to_string());
    args
}

/// The `docker buildx build` arguments for `variant`, labelled with its
/// `describe` envelope and pushed as `name` with OCI media types (so the index
/// can carry its annotation), writing its metadata to `metadata`.
pub(crate) fn build_args(
    variant: &VariantBuild,
    name: &str,
    metadata: &Path,
    describe: &str,
) -> Vec<String> {
    let mut args = variant_args(variant);
    args.push("--label".to_owned());
    args.push(format!("{DESCRIBE_LABEL}={describe}"));
    args.push("--output".to_owned());
    args.push(format!(
        "type=image,name={name},push=true,oci-mediatypes=true"
    ));
    args.push("--metadata-file".to_owned());
    args.push(metadata.display().to_string());
    args.push(variant.context.display().to_string());
    args
}

fn variant_args(variant: &VariantBuild) -> Vec<String> {
    let label = serde_json::to_string(&Value::Object(variant.label.clone()))
        .expect("a JSON map serializes");
    let mut args: Vec<String> = ["build", "--platform", "linux/amd64", "--file"]
        .map(str::to_owned)
        .into();
    args.push(variant.dockerfile.display().to_string());
    if let Some(target) = &variant.target {
        args.push("--target".to_owned());
        args.push(target.clone());
    }
    for (key, value) in &variant.build_args {
        args.push("--build-arg".to_owned());
        args.push(format!("{key}={value}"));
    }
    args.push("--label".to_owned());
    args.push(format!("{PACKAGE_LABEL}={label}"));
    args
}

/// The real builder: `docker buildx build`, its progress on stderr.
pub(crate) struct DockerBuilder;

impl Builder for DockerBuilder {
    fn build(&self, args: &[String]) -> Result<String> {
        let metadata = args
            .iter()
            .position(|arg| arg == "--metadata-file")
            .and_then(|at| args.get(at + 1))
            .context("build arguments without --metadata-file")?;
        buildx(args)?;
        let raw = std::fs::read_to_string(metadata)
            .with_context(|| format!("reading the build metadata {metadata}"))?;
        let _ = std::fs::remove_file(metadata);
        pushed_digest(&raw)
    }

    fn describe(&self, args: &[String], image: &str) -> Result<String> {
        let described = buildx(args).and_then(|()| {
            let config = docker_inspect(image)?;
            match config.labels.get(DESCRIBE_LABEL) {
                Some(raw) => Ok(raw.clone()),
                None => run_describe(&describe_run_args(image, &config, Some("linux/amd64"))?),
            }
        });
        let _ = Command::new("docker")
            .args(["image", "rm", "--force", image])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        described
    }
}

fn buildx(args: &[String]) -> Result<()> {
    let status = Command::new("docker")
        .arg("buildx")
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .status()
        .context("running docker buildx build (is docker with buildx installed?)")?;
    if !status.success() {
        bail!("docker buildx build failed ({status})");
    }
    Ok(())
}

/// The digest in a `--metadata-file`: what was pushed.
pub(crate) fn pushed_digest(metadata: &str) -> Result<String> {
    let metadata: Value =
        serde_json::from_str(metadata).context("the build metadata is not JSON")?;
    match metadata["containerimage.digest"].as_str() {
        Some(digest) if digest.starts_with("sha256:") => Ok(digest.to_owned()),
        _ => bail!("the build metadata names no pushed digest (containerimage.digest)"),
    }
}
