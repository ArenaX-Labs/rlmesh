//! Episodes collected from the rolling recordings: each links the
//! segments of its take into `collected/{dataset}/{unix_ms}/` with an
//! `episode.json`.

use std::path::PathBuf;

use crate::record::RecordError;
use crate::record::rolling::{Rolling, file_name, link_since, unix_ms};
use crate::wire::SessionId;

/// A collected episode's outcome, written beside its segments as
/// `episode.json` (`task`, `start_ns`, `end_ns`, `success`).
#[derive(Clone, Debug, PartialEq)]
pub struct Episode {
    /// What the operator was doing.
    pub task: String,
    /// When it started, session time (as recorded log times count it).
    pub start_ns: i64,
    /// When it ended.
    pub end_ns: i64,
    /// The operator's verdict, if given.
    pub success: Option<bool>,
}

/// Collects `session`'s rolling segments written since `started` (wall
/// clock) as an episode of `dataset`, in `collected/{dataset}/{unix_ms}/`
/// with its `episode.json`. Nothing purges collected episodes; returns
/// the directory.
// TODO: an episode longer than the rolling budget (30 min or 20 GB) loses
// its purged start; link segments as they open while an episode runs when
// takes get that long.
pub fn collect(
    rolling: &Rolling,
    session: SessionId,
    dataset: &str,
    episode: &Episode,
    started: std::time::SystemTime,
) -> Result<PathBuf, RecordError> {
    let dir = rolling
        .dir
        .join("collected")
        .join(file_name(dataset))
        .join(unix_ms(started).to_string());
    link_since(rolling, session, started, &dir)?;
    let json = serde_json::json!({
        "session": session.to_string(),
        "task": episode.task,
        "start_ns": episode.start_ns,
        "end_ns": episode.end_ns,
        "success": episode.success,
    });
    let path = dir.join("episode.json");
    std::fs::write(&path, format!("{json:#}\n"))
        .map_err(|source| RecordError::Io { path, source })?;
    Ok(dir)
}
