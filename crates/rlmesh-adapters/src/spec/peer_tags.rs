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
    take_unknown(&mut json, false, &mut skipped);
    let tags: EnvTags = parse_value(json)?;
    unknown_in(&tags.observation, "observation", &mut skipped);
    for (i, component) in tags.action.components.iter().enumerate() {
        let at = format!("action.components[{i}]");
        list(component.unknown.keys(), &at, &mut skipped);
    }
    Ok((tags, skipped))
}

/// The tags in `json` for a reader that must understand each key: only those marked ignorable
/// (`x-`, `ext.`) are skipped, wherever they stand.
///
/// # Errors
/// The path of a value or an unmarked key this build cannot read.
pub fn read_marked_tags(mut json: Value) -> Result<EnvTags, String> {
    take_unknown(&mut json, true, &mut Vec::new());
    parse_value(json)
}

/// Takes the keys out of `json` that the tags' own structs would refuse: those this build does not
/// know, or of these only the ones marked ignorable.
fn take_unknown(json: &mut Value, marked: bool, skipped: &mut Vec<String>) {
    keep(json, "", &["observation", "action"], marked, skipped);
    if let Some(action) = json.get_mut("action") {
        keep(action, "action", &["components", "clip"], marked, skipped);
        let components = action.get_mut("components").and_then(Value::as_array_mut);
        for (i, component) in components.into_iter().flatten().enumerate() {
            if let Some(encoding) = component.get_mut("encoding") {
                let at = format!("action.components[{i}].encoding");
                let known = ["base", "name", "from_base", "to_base"];
                keep(encoding, &at, &known, marked, skipped);
            }
        }
    }
    if let Some(observation) = json.get_mut("observation") {
        keep_nodes(observation, "observation", marked, skipped);
    }
}

fn list<'a>(keys: impl Iterator<Item = &'a String>, at: &str, skipped: &mut Vec<String>) {
    let unmarked = keys.filter(|name| !is_reserved_ext(name));
    skipped
        .extend(unmarked.map(|name| format!("{at}{}", key(name)).trim_start_matches('.').into()));
}

/// Takes every key but `known` out of the object at `at`, or every `marked` one of them.
fn keep(json: &mut Value, at: &str, known: &[&str], marked: bool, skipped: &mut Vec<String>) {
    if let Some(object) = json.as_object_mut() {
        let stays = |name: &str| known.contains(&name) || (marked && !is_reserved_ext(name));
        list(object.keys().filter(|name| !stays(name)), at, skipped);
        object.retain(|name, _| stays(name));
    }
}

fn keep_nodes(node: &mut Value, at: &str, marked: bool, skipped: &mut Vec<String>) {
    match node {
        Value::Array(items) => {
            for (i, item) in items.iter_mut().enumerate() {
                keep_nodes(item, &format!("{at}[{i}]"), marked, skipped);
            }
        }
        Value::Object(object) => match object.get("type").map(Value::as_str) {
            Some(Some("split")) => keep(node, at, &["type", "fields"], marked, skipped),
            Some(_) => {}
            None => {
                object.retain(|name, child| !is_reserved_ext(name) || holds_a_tag(child));
                for (name, child) in object {
                    keep_nodes(child, &format!("{at}{}", key(name)), marked, skipped);
                }
            }
        },
        _ => {}
    }
}

/// An env may name an observation as an ignorable key is named; what stands there tells them apart.
fn holds_a_tag(node: &Value) -> bool {
    match node {
        Value::Array(items) => items.iter().any(holds_a_tag),
        Value::Object(object) => match object.get("type") {
            Some(kind) if kind.is_string() => true,
            _ => object.values().any(holds_a_tag),
        },
        _ => false,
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
    use crate::spec::reject_bare_fields_env;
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
            object["ext.note"] = json!({"a": 1});
            let (read, skipped) = read_peer_tags(newer.clone()).expect(named);
            assert_eq!(skipped, [named]);
            assert_eq!(read.action.clip, known.action.clip, "{named}");

            let strict = |tags| {
                let tags = read_marked_tags(tags)?;
                reject_bare_fields_env(&tags).map(|()| tags)
            };
            let refused = strict(newer.clone()).expect_err(named);
            assert!(refused.contains("later"), "{refused}");
            let object = newer.pointer_mut(at).and_then(Value::as_object_mut);
            object.expect("a place").remove("later");
            let read = strict(newer).expect(named);
            assert_eq!(read.action.clip, known.action.clip, "{named}");
        }
        let mut newer = tags();
        newer["observation"]["cam"] = json!({"type": "depth", "role": "depth/primary"});
        let (_, skipped) = read_peer_tags(newer).expect("a later leaf type");
        assert_eq!(skipped, ["observation.cam (type \"depth\")"]);
    }

    #[test]
    fn a_marked_key_beside_the_observations_is_skipped_unless_it_is_one() {
        let mut newer = tags();
        newer["observation"]["x-note"] = json!({"written": ["by", "a later env"]});
        let expected = read_marked_tags(tags()).expect("today's tags");
        assert_eq!(read_marked_tags(newer.clone()), Ok(expected.clone()));
        assert_eq!(read_peer_tags(newer), Ok((expected, Vec::new())));

        let mut named = tags();
        named["observation"]["x-pos"] = json!({"a": {"type": "state", "role": "proprio/eef_pos"}});
        for tags in [
            read_marked_tags(named.clone()),
            read_peer_tags(named).map(|(t, _)| t),
        ] {
            let ObsNode::Dict(nodes) = tags.expect("a tag").observation else {
                panic!("not a Dict");
            };
            assert!(nodes.contains_key("x-pos"));
        }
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
