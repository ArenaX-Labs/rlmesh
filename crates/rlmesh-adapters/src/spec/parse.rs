use std::fmt::Display;

use serde::de::DeserializeOwned;

pub fn parse<T: DeserializeOwned>(json: &str) -> Result<T, String> {
    let mut deserializer = serde_json::Deserializer::from_str(json);
    let value = serde_path_to_error::deserialize(&mut deserializer).map_err(|error| {
        if error.inner().is_data() {
            located(error)
        } else {
            error.into_inner().to_string()
        }
    })?;
    // One value is all the read above takes, so trailing junk is this call's to refuse.
    deserializer.end().map_err(|error| error.to_string())?;
    Ok(value)
}

pub fn parse_value<T: DeserializeOwned>(json: serde_json::Value) -> Result<T, String> {
    serde_path_to_error::deserialize(json).map_err(located)
}

fn located(error: serde_path_to_error::Error<serde_json::Error>) -> String {
    let path = error.path().to_string();
    let error = error.into_inner().to_string();
    // rsplit, not split: the echoed content can itself contain " at line ".
    let message = error.rsplit_once(" at line ").map_or(&*error, |(m, _)| m);
    match path.as_str() {
        "." => message.trim_start_matches('.').to_owned(),
        _ => at_step(path, message),
    }
}

/// A message that begins with `.` or `[` already carries the rest of the path: a tree reads its
/// nodes from buffers, and each level adds its own.
pub(super) fn at_step(step: impl Display, message: impl Display) -> String {
    let message = message.to_string();
    let joint = if message.starts_with(['.', '[']) {
        ""
    } else {
        ": "
    };
    format!("{step}{joint}{message}")
}

/// The tag goes first, so that the capture of unknown fields does not take it.
pub(super) fn payload<T: DeserializeOwned>(mut leaf: serde_json::Value) -> Result<T, String> {
    if let Some(fields) = leaf.as_object_mut() {
        fields.remove("type");
    }
    serde_path_to_error::deserialize(leaf).map_err(|error| match error.path().to_string() {
        path if path == "." => error.into_inner().to_string(),
        path => at_step(format!(".{path}"), error.into_inner()),
    })
}

pub(super) fn key(key: &str) -> String {
    if key
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || "_-".contains(c))
    {
        format!(".{key}")
    } else {
        format!("[{key:?}]")
    }
}
