//! A session's view: its robots' parts in one path tree, which a
//! controller binds against when the run names no robot and the session has
//! more than one. Each robot's parts appear under its own name and keep their
//! robot, channel and frame.

#[allow(unused_imports)]
use crate::prelude::*;

use crate::wire::path::MAX_SEGMENT_LEN;
use crate::wire::{PartPath, PartSpec, ParticipantId};

/// The view's name: a binding against it targets `scene`.
pub const VIEW: &str = "scene";

/// One robot's place in the view: its parts appear under `at`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Place {
    /// The robot.
    pub robot: ParticipantId,
    /// Where its parts appear in the view.
    pub at: String,
}

/// Each robot at its own name (`gimbal-1` at `gimbal_1`: a path segment is
/// `[a-z][a-z0-9_]*`). Selectors name the robot (`gimbal-1:servos`); two
/// names that read alike get a numbered suffix.
pub fn each_at_its_name(robots: &[&ParticipantId]) -> Vec<Place> {
    let mut places: Vec<Place> = Vec::with_capacity(robots.len());
    for robot in robots {
        let mut base: String = robot
            .as_str()
            .chars()
            .map(|c| match c.to_ascii_lowercase() {
                c @ ('a'..='z' | '0'..='9') => c,
                _ => '_',
            })
            .collect();
        if !base.starts_with(|c: char| c.is_ascii_lowercase()) {
            base.insert(0, 'r');
        }
        base.truncate(MAX_SEGMENT_LEN - 4);
        let mut at = base.clone();
        let mut n = 1;
        while places.iter().any(|p| p.at == at) {
            n += 1;
            at = alloc::format!("{base}_{n}");
        }
        places.push(Place {
            robot: (*robot).clone(),
            at,
        });
    }
    places
}

/// The view's parts: every placed robot's parts, renamed to their view
/// paths. Channel ids, robots and frames stay.
///
/// # Errors
/// A view path exceeding the length or depth limits, naming the part.
pub fn parts(parts: &[PartSpec], places: &[Place]) -> Result<Vec<PartSpec>, String> {
    let mut view: Vec<PartSpec> = Vec::new();
    for place in places {
        for part in parts.iter().filter(|p| p.owner == place.robot) {
            let path = part.path.as_str();
            let placed = format!("{}/{path}", place.at);
            let renamed = PartPath::new(placed.as_str()).map_err(|e| {
                format!(
                    "{}:{path} placed at {:?} is {placed}: {}; give it a shorter path",
                    part.owner, place.at, e.reason
                )
            })?;
            let mut part = part.clone();
            part.path = renamed;
            view.push(part);
        }
    }
    Ok(view)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::normalise::normalise;
    use crate::wire::version::SPEC_VERSION;

    fn id(robot: &str) -> ParticipantId {
        ParticipantId::new(robot).expect("id")
    }

    fn texts(robot: &str, paths: &[&str]) -> Vec<PartSpec> {
        let map: Vec<String> = paths
            .iter()
            .map(|p| format!(r#""{p}": {{"kind": "text"}}"#))
            .collect();
        normalise(&id(robot), SPEC_VERSION, &format!("{{{}}}", map.join(","))).expect("map")
    }

    #[test]
    fn each_robot_sits_at_its_name_numbered_when_two_read_alike() {
        let long = "x".repeat(40);
        let robots: Vec<ParticipantId> = [
            "eye-1",
            "eye_1",
            "eye.1",
            "9lives",
            &long,
            &format!("{long}y"),
        ]
        .into_iter()
        .map(id)
        .collect();
        let places = each_at_its_name(&robots.iter().collect::<Vec<_>>());
        let at: Vec<&str> = places.iter().map(|p| p.at.as_str()).collect();
        let short = "x".repeat(MAX_SEGMENT_LEN - 4);
        assert_eq!(
            at,
            [
                "eye_1",
                "eye_1_2",
                "eye_1_3",
                "r9lives",
                short.as_str(),
                format!("{short}_2").as_str()
            ]
        );
    }

    #[test]
    fn each_robots_parts_appear_under_its_place() {
        let mut robot = texts("left", &["arm", "arm/tip"]);
        robot.extend(texts("right", &["arm"]));
        let places = each_at_its_name(&[&id("left"), &id("right")]);
        let view = parts(&robot, &places).expect("view");
        let named: Vec<(&str, &str)> = view
            .iter()
            .map(|p| (p.owner.as_str(), p.path.as_str()))
            .collect();
        assert_eq!(
            named,
            [
                ("left", "left/arm"),
                ("left", "left/arm/tip"),
                ("right", "right/arm")
            ]
        );
    }
}
