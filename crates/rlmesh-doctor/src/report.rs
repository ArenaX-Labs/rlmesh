use std::collections::BTreeMap;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

pub const SCHEMA_VERSION: u32 = 1;
const KNEE_GAIN: f64 = 1.10;
const KNEE_LATENCY_CEILING_MS: f64 = 250.0;
const KNEE_LATENCY_OVER_SINGLE: f64 = 2.0;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProbeReport {
    pub schema_version: u32,
    pub subject: ProbeSubject,
    pub started_at: DateTime<Utc>,
    pub ended_at: DateTime<Utc>,
    pub env: ProbeEnv,
    pub peer: ProbePeer,
    pub checks: Vec<ProbeCheck>,
    pub observed: Observed,
    pub baseline: Vec<BaselinePoint>,
    pub recommendation: Recommendation,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preview: Option<ProbePreview>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProbePreview {
    pub video: String,
    pub image: String,
    pub frames: u32,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProbeSubject {
    #[default]
    Model,
    Environment,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProbeEnv {
    pub repo: String,
    pub env_id: String,
    pub digest: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProbePeer {
    pub package_version: String,
    pub language: String,
    pub language_version: String,
    pub capabilities: Vec<String>,
    /// A registry completes an image without a describe label from it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub describe: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CheckStatus {
    Pass,
    Warn,
    Fail,
    Skip,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProbeCheck {
    pub name: String,
    pub status: CheckStatus,
    pub detail: String,
    pub tags: Vec<String>,
    pub metrics: BTreeMap<String, f64>,
}

impl ProbeCheck {
    pub fn new(name: &str, status: CheckStatus, detail: impl Into<String>) -> Self {
        Self {
            name: name.to_string(),
            status,
            detail: detail.into(),
            tags: Vec::new(),
            metrics: BTreeMap::new(),
        }
    }

    pub fn skipped(name: &str, reason: &str) -> Self {
        Self::new(name, CheckStatus::Skip, reason)
    }

    pub fn tag(mut self, tag: &str) -> Self {
        self.tags.push(tag.to_string());
        self
    }

    pub fn metric(mut self, key: &str, value: f64) -> Self {
        self.metrics.insert(key.to_string(), value);
        self
    }

    pub fn detail_suffix(mut self, suffix: String) -> Self {
        self.detail.push_str(&suffix);
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RenderRequest {
    pub role: String,
    pub height: u32,
    pub width: u32,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Observed {
    #[serde(
        default,
        alias = "actionHorizon",
        skip_serializing_if = "Option::is_none"
    )]
    pub native_chunk: Option<u32>,
    #[serde(
        default,
        alias = "actionHorizonElastic",
        skip_serializing_if = "Option::is_none"
    )]
    pub native_chunk_elastic: Option<bool>,
    /// From the model's own `ResolveAdapterResponse`, not from the probe's sweep.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_chunk_declared: Option<bool>,
    /// Read off the model spec, so it survives a failed resolve.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub render_requests: Vec<RenderRequest>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supports_batching: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_ok_batch: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deterministic: Option<bool>,
    /// Episodes seeded alike answered identically, whether or not `deterministic`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seeded_reproducible: Option<bool>,
    /// Episodes seeded differently answered differently; `None` with a zero determinism floor,
    /// where two seeds agreeing proves nothing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed_sensitive: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stateless: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub env_reset_reproducible: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub env_state_reproducible: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub env_image_reproducible: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BaselinePoint {
    pub batch_size: u32,
    pub iterations: u32,
    pub p50_ms: f64,
    pub p95_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint_p50_ms: Option<f64>,
    pub predicts_per_s: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Recommendation {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_chunk: Option<u32>,
    /// No ceiling was found: never clamp such a model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_chunk_elastic: Option<bool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub render_requests: Vec<RenderRequest>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_batch_size: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_window_ms: Option<u64>,
}

impl Recommendation {
    pub fn derive(observed: &Observed, baseline: &[BaselinePoint]) -> Self {
        Self {
            native_chunk: observed.native_chunk.filter(|chunk| *chunk > 1),
            native_chunk_elastic: observed.native_chunk_elastic.filter(|elastic| *elastic),
            render_requests: observed.render_requests.clone(),
            max_batch_size: knee_batch_size(baseline, observed.max_ok_batch),
            batch_window_ms: Some(rlmesh::BatchOptions::default().batch_window_ms),
        }
    }
}

/// A point that gains too little is stepped over: a larger batch may still win.
pub fn knee_batch_size(baseline: &[BaselinePoint], max_ok_batch: Option<u32>) -> Option<u32> {
    let first = baseline.first()?;
    let ceiling_ms = KNEE_LATENCY_CEILING_MS.max(first.p50_ms * KNEE_LATENCY_OVER_SINGLE);
    let chosen = baseline
        .iter()
        .filter(|point| max_ok_batch.is_none_or(|cap| point.batch_size <= cap))
        .fold(first, |best, point| {
            if point.p50_ms <= ceiling_ms && point.predicts_per_s >= best.predicts_per_s * KNEE_GAIN
            {
                point
            } else {
                best
            }
        });
    Some(chosen.batch_size)
}

#[cfg(test)]
mod tests;
