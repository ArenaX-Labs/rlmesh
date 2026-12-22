//! Reads the tags a peer's env publishes, which a later release may have written.
//!
//! This reader and the structs it fills are part of table 1, by which a Gym env's spaces become
//! parts on the pair (`rlmesh`'s `lockstep/part_roles.rs`): a driver that reads other tags out of
//! the same text builds other parts and refuses the env. After 0.2.0 it may learn new tags, never
//! read an old one differently.

use serde_json::Value;

use super::env_tags::{EnvTags, ObsLeaf, ObsNode};
use super::parse::{key, parse_value};
use super::strict::is_reserved_ext;

/// The tags in `json`, and the path of each key and leaf type in it that this build does not know
/// and skipped (`action.later`, `observation.cam.lens`). Keys marked ignorable (`x-`, `ext.`) are
/// not listed.
///
/// # Errors
/// The path of a value this build cannot read, and what it reads there.
pub fn read_peer_tags(mut json: Value) -> Result<(EnvTags, Vec<String>), String> {
    let mut skipped = Vec::new();
    keep(&mut json, "", &["observation", "action"], &mut skipped);
    if let Some(action) = json.get_mut("action") {
        keep(action, "action", &["components", "clip"], &mut skipped);
        let components = action.get_mut("components").and_then(Value::as_array_mut);
        for (i, component) in components.into_iter().flatten().enumerate() {
            if let Some(encoding) = component.get_mut("encoding") {
                let at = format!("action.components[{i}].encoding");
                let known = ["base", "name", "from_base", "to_base"];
                keep(encoding, &at, &known, &mut skipped);
            }
        }
    }
    if let Some(observation) = json.get_mut("observation") {
        keep_splits(observation, "observation", &mut skipped);
    }
    let tags: EnvTags = parse_value(json)?;
    unknown_in(&tags.observation, "observation", &mut skipped);
    for (i, component) in tags.action.components.iter().enumerate() {
        let at = format!("action.components[{i}]");
        list(component.unknown.keys(), &at, &mut skipped);
    }
    Ok((tags, skipped))
}

fn list<'a>(keys: impl Iterator<Item = &'a String>, at: &str, skipped: &mut Vec<String>) {
    let unmarked = keys.filter(|name| !is_reserved_ext(name));
    skipped
        .extend(unmarked.map(|name| format!("{at}{}", key(name)).trim_start_matches('.').into()));
}

/// Takes every key but `known` out of the object at `at`, which would refuse the others.
fn keep(json: &mut Value, at: &str, known: &[&str], skipped: &mut Vec<String>) {
    if let Some(object) = json.as_object_mut() {
        let unknown = object.keys().filter(|name| !known.contains(&name.as_str()));
        list(unknown, at, skipped);
        object.retain(|name, _| known.contains(&name.as_str()));
    }
}

fn keep_splits(node: &mut Value, at: &str, skipped: &mut Vec<String>) {
    match node {
        Value::Array(items) => {
            for (i, item) in items.iter_mut().enumerate() {
                keep_splits(item, &format!("{at}[{i}]"), skipped);
            }
        }
        Value::Object(object) => match object.get("type").map(Value::as_str) {
            Some(Some("split")) => keep(node, at, &["type", "fields"], skipped),
            Some(_) => {}
            None => {
                for (name, child) in object {
                    keep_splits(child, &format!("{at}{}", key(name)), skipped);
                }
            }
        },
        _ => {}
    }
}

fn unknown_in(node: &ObsNode, at: &str, skipped: &mut Vec<String>) {
    match node {
        ObsNode::Dict(children) => {
            for (name, child) in children {
                unknown_in(child, &format!("{at}{}", key(name)), skipped);
            }
        }
        ObsNode::Tuple(items) => {
            for (i, item) in items.iter().enumerate() {
                unknown_in(item, &format!("{at}[{i}]"), skipped);
            }
        }
        ObsNode::Leaf(ObsLeaf::Image(tag)) => list(tag.unknown.keys(), at, skipped),
        ObsNode::Leaf(ObsLeaf::State(tag)) => list(tag.unknown.keys(), at, skipped),
        ObsNode::Leaf(ObsLeaf::Text(tag)) => list(tag.unknown.keys(), at, skipped),
        ObsNode::Leaf(ObsLeaf::Split(split)) => {
            for (i, field) in split.fields.iter().enumerate() {
                list(field.unknown.keys(), &format!("{at}.fields[{i}]"), skipped);
            }
        }
        ObsNode::Leaf(ObsLeaf::Unknown { kind, .. }) => {
            skipped.push(format!("{at} (type {kind:?})"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tags() -> Value {
        json!({
            "observation": {
                "cam": {"type": "image", "role": "image/primary"},
                "pair": [
                    {"type": "state", "role": "proprio/eef_pos"},
                    {"type": "split", "fields": [
                        {"role": "proprio/gripper_pos", "dim": 1}, {"dim": 2}]},
                ],
            },
            "action": {
                "components": [{"role": "action/delta_eef_rot", "dim": 3, "encoding":
                    {"base": "axis_angle", "name": "mine", "to_base": "m:f"}}],
                "clip": [-1.0, 1.0],
            },
        })
    }

    #[test]
    fn a_later_key_is_skipped_and_named_wherever_it_stands() {
        let (known, skipped) = read_peer_tags(tags()).expect("today's tags");
        assert_eq!(skipped, [""; 0]);
        for (at, named) in [
            ("", "later"),
            ("/action", "action.later"),
            ("/action/components/0", "action.components[0].later"),
            (
                "/action/components/0/encoding",
                "action.components[0].encoding.later",
            ),
            ("/observation/cam", "observation.cam.later"),
            ("/observation/pair/0", "observation.pair[0].later"),
            ("/observation/pair/1", "observation.pair[1].later"),
            (
                "/observation/pair/1/fields/0",
                "observation.pair[1].fields[0].later",
            ),
        ] {
            let mut newer = tags();
            let object = newer.pointer_mut(at).expect("a place");
            object["later"] = json!({"a": 1});
            object["x-note"] = json!("ignorable");
            let (read, skipped) = read_peer_tags(newer).expect(named);
            assert_eq!(skipped, [named]);
            assert_eq!(read.action.clip, known.action.clip, "{named}");
        }
        let mut newer = tags();
        newer["observation"]["cam"] = json!({"type": "depth", "role": "depth/primary"});
        let (_, skipped) = read_peer_tags(newer).expect("a later leaf type");
        assert_eq!(skipped, ["observation.cam (type \"depth\")"]);
    }

    #[test]
    fn a_value_it_cannot_read_is_named_with_its_tag() {
        let mut newer = tags();
        newer["observation"]["cam"]["layout"] = json!("hwc_planar");
        let why = read_peer_tags(newer).expect_err("a later layout");
        assert!(why.contains("observation.cam.layout"), "{why}");
        assert!(why.contains("hwc_planar"), "{why}");
    }
}
