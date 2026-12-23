mod serve;

pub use serve::{ServeCommand, check_serve_command, parse_serve_command, shell_words};

use std::collections::BTreeMap;

use rlmesh::binding::{Edition, PROTOCOL_GENERATION};
use rlmesh_session::wire::version::{
    PAIR_REVISION, PAIR_SINCE_WIRE_REVISION, WIRE_REVISION, wire_revision_name,
};
use serde::{Deserialize, Serialize};

pub const DESCRIBE_LABEL: &str = "dev.rlmesh.describe";
pub const PACKAGE_LABEL: &str = "dev.rlmesh.package";
pub const SERVE_PORT: u16 = rlmesh_session::address::DEFAULT_PORT;
pub const ADDRESS_ENV: &str = "RLMESH_ADDRESS";
/// Earlier releases read a workflow edition from it; nothing does now.
pub const WORKFLOW_EDITION_ENV: &str = "RLMESH_WORKFLOW_EDITION";

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckReport {
    #[serde(default)]
    pub failed: Vec<String>,
    #[serde(default)]
    pub warnings: Vec<String>,
    #[serde(default)]
    pub not_checked: Vec<String>,
    #[serde(default)]
    pub passed: Vec<String>,
}

impl CheckReport {
    pub fn ok(&self) -> bool {
        self.failed.is_empty()
    }

    /// A command or an `ENV` baked into an image may carry an invite.
    pub fn redacted(&self) -> CheckReport {
        let clean = |messages: &[String]| -> Vec<String> {
            messages
                .iter()
                .map(|m| rlmesh_session::address::redact_text(m))
                .collect()
        };
        CheckReport {
            failed: clean(&self.failed),
            warnings: clean(&self.warnings),
            not_checked: clean(&self.not_checked),
            passed: clean(&self.passed),
        }
    }

    pub fn extend(&mut self, other: CheckReport) {
        self.failed.extend(other.failed);
        self.warnings.extend(other.warnings);
        self.not_checked.extend(other.not_checked);
        self.passed.extend(other.passed);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Env,
    Model,
}

impl Kind {
    fn parse(raw: &str) -> Option<Self> {
        match raw {
            "env" => Some(Self::Env),
            "model" => Some(Self::Model),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Env => "env",
            Self::Model => "model",
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ImageConfig {
    pub os: String,
    pub architecture: String,
    pub entrypoint: Vec<String>,
    pub cmd: Vec<String>,
    pub env: Vec<String>,
    pub exposed_ports: Vec<String>,
    pub labels: BTreeMap<String, String>,
}

impl ImageConfig {
    /// As `docker image inspect <ref>` prints it, or its one object.
    pub fn from_docker_inspect(json: &str) -> Result<Self, String> {
        let value: serde_json::Value =
            serde_json::from_str(json).map_err(|err| format!("docker inspect JSON: {err}"))?;
        let entry = match value {
            serde_json::Value::Array(mut entries) => {
                if entries.is_empty() {
                    return Err("docker inspect returned no image".to_owned());
                }
                entries.swap_remove(0)
            }
            other => other,
        };
        let inspect: Inspect =
            serde_json::from_value(entry).map_err(|err| format!("docker inspect JSON: {err}"))?;
        Ok(Self::from_parts(
            inspect.os,
            inspect.architecture,
            inspect.config,
        ))
    }

    /// As `docker buildx imagetools inspect REF --format '{{json .Image}}'` prints it.
    pub fn from_oci_config(json: &str) -> Result<Self, String> {
        let oci: OciConfig =
            serde_json::from_str(json).map_err(|err| format!("OCI image config JSON: {err}"))?;
        Ok(Self::from_parts(oci.os, oci.architecture, oci.config))
    }

    fn from_parts(
        os: Option<String>,
        architecture: Option<String>,
        config: Option<InspectConfig>,
    ) -> Self {
        let config = config.unwrap_or_default();
        Self {
            os: os.unwrap_or_default(),
            architecture: architecture.unwrap_or_default(),
            entrypoint: config.entrypoint.unwrap_or_default(),
            cmd: config.cmd.unwrap_or_default(),
            env: config.env.unwrap_or_default(),
            exposed_ports: config
                .exposed_ports
                .unwrap_or_default()
                .into_keys()
                .collect(),
            labels: config.labels.unwrap_or_default(),
        }
    }

    pub fn kind(&self) -> Option<Kind> {
        self.labels
            .get(DESCRIBE_LABEL)
            .and_then(|raw| parse_describe_label(raw).ok())
            .and_then(|label| label.kind)
            .or_else(|| parse_serve_command(self).kind())
    }

    pub fn env_value(&self, key: &str) -> Option<&str> {
        self.env
            .iter()
            .find_map(|entry| entry.strip_prefix(key)?.strip_prefix('='))
    }

    pub fn exposes_port(&self, port: u16) -> bool {
        self.exposed_ports.iter().any(|entry| {
            let (number, protocol) = entry.split_once('/').unwrap_or((entry, "tcp"));
            protocol == "tcp" && number.parse() == Ok(port)
        })
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct Inspect {
    #[serde(default)]
    os: Option<String>,
    #[serde(default)]
    architecture: Option<String>,
    #[serde(default)]
    config: Option<InspectConfig>,
}

#[derive(Deserialize)]
struct OciConfig {
    #[serde(default)]
    os: Option<String>,
    #[serde(default)]
    architecture: Option<String>,
    #[serde(default)]
    config: Option<InspectConfig>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "PascalCase")]
struct InspectConfig {
    #[serde(default)]
    entrypoint: Option<Vec<String>>,
    #[serde(default)]
    cmd: Option<Vec<String>>,
    #[serde(default)]
    env: Option<Vec<String>>,
    #[serde(default)]
    exposed_ports: Option<BTreeMap<String, serde_json::Value>>,
    #[serde(default)]
    labels: Option<BTreeMap<String, String>>,
}

pub fn check_platform(config: &ImageConfig) -> CheckReport {
    let mut report = CheckReport::default();
    if config.os.is_empty() || config.architecture.is_empty() {
        report
            .not_checked
            .push("platform: the image config names no os/architecture".to_owned());
    } else if config.os != "linux" || config.architecture != "amd64" {
        report.failed.push(format!(
            "platform: image is {}/{}; RLMesh deploys linux/amd64 images (build with \
             --platform linux/amd64)",
            config.os, config.architecture
        ));
    } else {
        report.passed.push("platform: linux/amd64".to_owned());
    }
    report
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DescribeRuntime {
    #[serde(default)]
    pub package_version: Option<String>,
    #[serde(default)]
    pub protocol_generation: Option<String>,
    #[serde(default)]
    pub session_wire_revision: Option<u32>,
    #[serde(default)]
    pub pair_revision: Option<u32>,
    #[serde(default)]
    pub workflow_edition: Option<String>,
    #[serde(default)]
    pub os: Option<String>,
    #[serde(default)]
    pub arch: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DescribeLabel {
    pub kind: Option<Kind>,
    pub target: Option<String>,
    pub runtime: DescribeRuntime,
}

#[derive(Deserialize, Default)]
struct RawDescribe {
    #[serde(default)]
    schema_version: Option<serde_json::Value>,
    #[serde(default)]
    kind: Option<String>,
    #[serde(default)]
    target: Option<RawTarget>,
    #[serde(default)]
    runtime: Option<DescribeRuntime>,
}

#[derive(Deserialize, Default)]
struct RawTarget {
    #[serde(default)]
    entrypoint: Option<String>,
    #[serde(default)]
    qualname: Option<String>,
}

pub fn parse_describe_label(raw: &str) -> Result<DescribeLabel, String> {
    let describe: RawDescribe = serde_json::from_str(raw)
        .map_err(|err| format!("{DESCRIBE_LABEL} is not valid JSON: {err}"))?;
    if describe
        .schema_version
        .as_ref()
        .and_then(serde_json::Value::as_u64)
        != Some(1)
    {
        return Err(format!(
            "{DESCRIBE_LABEL} schema_version {} is not the supported version 1",
            describe.schema_version.unwrap_or(serde_json::Value::Null)
        ));
    }
    let kind = match describe.kind.as_deref() {
        Some(kind) => Some(
            Kind::parse(kind)
                .ok_or_else(|| format!("{DESCRIBE_LABEL} kind {kind:?} is not 'env' or 'model'"))?,
        ),
        None => None,
    };
    let target = describe.target.unwrap_or_default();
    Ok(DescribeLabel {
        kind,
        target: target
            .entrypoint
            .or(target.qualname)
            .filter(|target| !target.is_empty()),
        runtime: describe.runtime.unwrap_or_default(),
    })
}

fn missing_describe_note(config: &ImageConfig) -> String {
    let command = parse_serve_command(config);
    if command.serve.is_some() || command.argv.is_empty() {
        return format!(
            "labels: no {DESCRIBE_LABEL} label; a runner reads describe off the \
             rlmesh.serve handshake instead (run `rlmesh check <module:Class>` for the \
             class-level checks)"
        );
    }
    format!(
        "labels: no {DESCRIBE_LABEL} label; a runner reads describe off the served \
         peer's handshake, which a native (C/C++) env publishes through the C ABI when it \
         binds (a native model publishes none). To describe the image before it runs, bake \
         {DESCRIBE_LABEL}: for a Python class, what `rlmesh describe MODULE:CLASS --label` \
         prints run in the image; for a native env, its describe JSON \
         (`rlmesh_env_describe_json`, C++ `EnvServer::describe_json()`)"
    )
}

pub fn check_labels(config: &ImageConfig) -> (CheckReport, Option<DescribeLabel>) {
    let mut report = CheckReport::default();
    let label = match config.labels.get(DESCRIBE_LABEL) {
        None => {
            report.not_checked.push(missing_describe_note(config));
            None
        }
        Some(raw) => match parse_describe_label(raw) {
            Ok(label) => {
                report.passed.push(format!(
                    "labels: {DESCRIBE_LABEL} describes {} {}",
                    label.kind.map_or("?", Kind::name),
                    label.target.as_deref().unwrap_or("?")
                ));
                Some(label)
            }
            Err(message) => {
                report.failed.push(format!("labels: {message}"));
                None
            }
        },
    };
    if let Some(raw) = config.labels.get(PACKAGE_LABEL) {
        match serde_json::from_str::<serde_json::Value>(raw) {
            Ok(serde_json::Value::Object(package)) => {
                if package
                    .get("schemaVersion")
                    .and_then(serde_json::Value::as_u64)
                    != Some(1)
                {
                    report.failed.push(format!(
                        "labels: {PACKAGE_LABEL} schemaVersion {} is not the supported \
                         version 1 (readers ignore the label)",
                        package
                            .get("schemaVersion")
                            .unwrap_or(&serde_json::Value::Null)
                    ));
                }
            }
            Ok(_) => report
                .failed
                .push(format!("labels: {PACKAGE_LABEL} must be a JSON object")),
            Err(err) => report
                .failed
                .push(format!("labels: {PACKAGE_LABEL} is not valid JSON: {err}")),
        }
    }
    (report, label)
}

pub fn check_label_runtime(runtime: &DescribeRuntime) -> CheckReport {
    let mut report = CheckReport::default();
    match runtime.os.as_deref().map(str::trim) {
        None | Some("") => {}
        Some("linux") => report
            .passed
            .push("labels: describe label generated on linux".to_owned()),
        Some(os) => report.failed.push(format!(
            "labels: the describe label was generated on {os}; a label whose runtime.os \
             is not linux is rejected when the image is admitted. Bake it inside the image (docker run ... rlmesh \
             describe --label), not on the host"
        )),
    }
    match runtime.arch.as_deref().map(str::trim) {
        None | Some("") | Some("x86_64") | Some("amd64") => {}
        Some(arch) => report.warnings.push(format!(
            "labels: the describe label was generated on {arch}; the image runs on amd64, \
             so what the host could build may not be what the image builds"
        )),
    }
    report
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EditionTarget {
    pub editions: Option<Vec<String>>,
    pub name: String,
    pub wire_revision: Option<u32>,
}

impl EditionTarget {
    pub fn this_build() -> Self {
        Self {
            editions: Some(known_editions()),
            name: "this rlmesh build".to_owned(),
            wire_revision: Some(WIRE_REVISION),
        }
    }

    pub fn platform(editions: Option<Vec<String>>, wire_revision: Option<u32>) -> Self {
        Self {
            editions,
            name: "the target platform".to_owned(),
            wire_revision,
        }
    }
}

fn known_editions() -> Vec<String> {
    Edition::ALL
        .iter()
        .map(|edition| edition.name().to_owned())
        .collect()
}

pub fn platform_editions(editions: &[String]) -> Vec<String> {
    editions
        .iter()
        .map(|edition| edition.trim().to_owned())
        .filter(|edition| !edition.is_empty())
        .collect()
}

pub fn check_editions(runtime: &DescribeRuntime, target: &EditionTarget) -> CheckReport {
    let mut report = CheckReport::default();
    let name = &target.name;
    match runtime.protocol_generation.as_deref().map(str::trim) {
        None | Some("") => report.not_checked.push(
            "editions: describe carries no protocol_generation (built with an rlmesh before \
             the field); the session handshake checks it when the image runs"
                .to_owned(),
        ),
        Some("rlmesh-wire-v1") => report.failed.push(
            "editions: this rlmesh-wire-v1 image needs a RLMesh 0.1 runner; rebuild it with RLMesh 0.2 to use realtime sessions".to_owned(),
        ),
        Some(generation) if generation != PROTOCOL_GENERATION => report.failed.push(format!(
            "editions: the image speaks protocol generation {generation}; {name} speaks \
             {PROTOCOL_GENERATION}; rebuild the image with an rlmesh of that generation"
        )),
        Some(_) => {
            report.passed.push(format!(
                "editions: protocol generation {PROTOCOL_GENERATION}"
            ));
            check_revision(runtime, target, &mut report);
        }
    }
    match runtime
        .workflow_edition
        .as_deref()
        .map(str::trim)
        .filter(|edition| !edition.is_empty())
    {
        None => report.not_checked.push(
            "editions: describe carries no workflow_edition (built with an rlmesh before the \
             field)"
                .to_owned(),
        ),
        Some(edition) if target.editions.is_none() => report.not_checked.push(format!(
            "editions: workflow edition {edition}: {name} names no editions; pass \
             --platform-editions"
        )),
        Some(edition)
            if target
                .editions
                .iter()
                .flatten()
                .any(|known| known == edition) =>
        {
            report.passed.push(format!(
                "editions: workflow edition {edition}, which {name} knows"
            ))
        }
        Some(edition) => report.warnings.push(format!(
            "editions: the image declares workflow edition {edition}, which {name} does not \
             know (it knows {:?}); a runtime that reads the driver defaults an image publishes \
             runs it on those values, and one built before them refuses an edition it does not \
             know{}",
            target.editions.as_deref().unwrap_or_default(),
            rlmesh::binding::renamed_edition_hint(edition)
                .map(|hint| format!(" ({hint})"))
                .unwrap_or_default(),
        )),
    }
    report
}

/// The first release with the pair is the only one whose label does not name its pair revision.
fn unnamed_pair_revision(session: u32) -> Option<u32> {
    (session == PAIR_SINCE_WIRE_REVISION).then_some(1)
}

impl DescribeRuntime {
    fn spoken_pair_revision(&self) -> Option<u32> {
        self.pair_revision
            .or_else(|| unnamed_pair_revision(self.session_wire_revision?))
    }
}

impl EditionTarget {
    fn spoken_pair_revision(&self) -> Option<u32> {
        let session = self.wire_revision?;
        (session == WIRE_REVISION)
            .then_some(PAIR_REVISION)
            .or_else(|| unnamed_pair_revision(session))
    }
}

/// An image is an env or a model, which its driver reaches over the pair: the robot session's
/// revision decides only for an image or a target from before the pair.
fn check_revision(runtime: &DescribeRuntime, target: &EditionTarget, report: &mut CheckReport) {
    match (
        runtime.spoken_pair_revision(),
        target.spoken_pair_revision(),
    ) {
        (Some(image), Some(own)) if image == own => {
            report.passed.push(format!("editions: pair revision {own}"));
        }
        (Some(image), Some(own)) => report.failed.push(format!(
            "editions: the image speaks pair revision {image}, {} speaks pair revision {own}; \
             rebuild the image with the rlmesh release {} runs",
            target.name, target.name,
        )),
        _ => check_wire_revision(runtime.session_wire_revision, target, report),
    }
}

fn check_wire_revision(image: Option<u32>, target: &EditionTarget, report: &mut CheckReport) {
    let Some(own) = target.wire_revision else {
        report.not_checked.push(format!(
            "editions: session wire revision {}: {} names no wire revision; pass \
             --platform-wire-revision",
            image.map_or("absent".to_owned(), |revision| revision.to_string()),
            target.name,
        ));
        return;
    };
    match image {
        None => report.warnings.push(format!(
            "editions: describe carries no session_wire_revision (an rlmesh 0.2 pre-release \
             from before the field, whose session host listened on four ports); this rlmesh \
             speaks revision {WIRE_REVISION}: rebuild the image against it"
        )),
        Some(revision) if revision != own => report.failed.push(format!(
            "editions: the image speaks session wire revision {revision} ({}), {} speaks \
             revision {own} ({}); rebuild both from the same release",
            wire_revision_name(revision),
            target.name,
            wire_revision_name(own),
        )),
        Some(_) => report
            .passed
            .push(format!("editions: session wire revision {own}")),
    }
}

pub fn check_image(config: &ImageConfig, target: Option<&EditionTarget>) -> CheckReport {
    let mut report = check_platform(config);
    let (labels, describe) = check_labels(config);
    let kind = describe.as_ref().and_then(|label| label.kind);
    report.extend(check_serve_command(config, kind));
    report.extend(labels);
    report.extend(crate::variant::check_variant(config));
    match describe {
        Some(label) => {
            let command = parse_serve_command(config);
            if let (Some(served), Some(described)) = (&command.target, &label.target)
                && served != described
            {
                report.failed.push(format!(
                    "entrypoint: serves {served:?} but the describe label is for {described:?}"
                ));
            }
            report.extend(check_label_runtime(&label.runtime));
            if config.env_value(WORKFLOW_EDITION_ENV).is_some() {
                report.warnings.push(format!(
                    "editions: the image sets {WORKFLOW_EDITION_ENV}, which rlmesh no longer \
                     reads; the edition is the one declared in source and stamped in the label"
                ));
            }
            match target {
                Some(target) => report.extend(check_editions(&label.runtime, target)),
                None => report.not_checked.push(
                    "editions: no editions to check against; pass --platform-editions \
                     with the list `rlmesh version` prints on the target's rlmesh"
                        .to_owned(),
                ),
            }
        }
        None => report.not_checked.push(
            "editions: not checked without a describe label; the session handshake checks \
             them when the image runs"
                .to_owned(),
        ),
    }
    report
}

#[cfg(test)]
mod tests;
