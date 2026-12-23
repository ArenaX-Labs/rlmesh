//! - Unknown fields are ignored; unknown enum values are refused where safety depends on them
//!   (`Mode`, `PriorityClass`, `EdgeMode`, dtypes) and ignored elsewhere.
//! - A new field that changes how an old one is read is sent only to a peer that lists its feature:
//!   an older one skips the field in silence and misreads the old one.
//! - An env server runs a step, a play or a plan only for lanes whose last reset on the connection
//!   succeeded, so no client steps on into an episode it did not start.
//! - On a pair, an unknown request arm is refused `UNSUPPORTED`, unrun, and an unknown answer arm
//!   fails its one call. An unknown envelope kind or version is never answered, so a new one needs
//!   a feature.

use crate::prelude::*;

pub const PROTOCOL_GENERATION: &str = "rlmesh-realtime-v1";

pub const GENERATION: u32 = 2;

pub const PROTOCOL_MINOR: u32 = 0;

pub const SPEC_VERSION: u32 = 1;

/// For what a Gym env's spaces and tags become. The rule for changing it is in `rlmesh`'s
/// `lockstep/part_roles.rs`.
pub const ENV_SPEC_VERSION: u32 = 1;

/// Bumped on any change that breaks the robot session's wire. 0 on the wire means absent.
pub const WIRE_REVISION: u32 = 5;

/// Separate from `WIRE_REVISION`, so the session can change without touching the pair. Frozen at
/// 0.2.0.
pub const PAIR_REVISION: u32 = 1;

/// A driver on an earlier one dials a served env as a robot session and waits for its host.
pub const PAIR_SINCE_WIRE_REVISION: u32 = 4;

/// Oldest first.
pub const WORKFLOW_EDITIONS: &[&str] = &["2026.12"];

const REVISIONS: &[&str] = &[
    "four ports: an earlier 0.2 pre-release",
    "negotiated editions: 0.2.0-alpha.1",
    "declared editions: 0.2.0-alpha.2 to 0.2.0-alpha.7",
    "no lobby",
    "the pair channel: 0.2.0-alpha.8",
    "robot sessions without lockstep",
];

pub fn wire_revision_name(revision: u32) -> &'static str {
    usize::try_from(revision)
        .ok()
        .and_then(|r| REVISIONS.get(r))
        .copied()
        .unwrap_or("a later pre-release")
}

/// `None` when it is this build's.
pub fn host_revision_mismatch(host: &str, revision: u32) -> Option<String> {
    (revision != WIRE_REVISION).then(|| {
        format!(
            "{host} speaks session wire revision {revision} ({}); this build speaks revision \
             {WIRE_REVISION} ({}); rebuild both from the same release",
            wire_revision_name(revision),
            wire_revision_name(WIRE_REVISION),
        )
    })
}

/// `None` when it is this build's.
pub fn participant_revision_mismatch(participant: &str, revision: u32) -> Option<String> {
    (revision != WIRE_REVISION).then(|| {
        format!(
            "participant {participant} speaks session wire revision {revision} ({}); this host \
             speaks revision {WIRE_REVISION} ({}); rebuild both from the same release",
            wire_revision_name(revision),
            wire_revision_name(WIRE_REVISION),
        )
    })
}

/// `None` when it is this build's.
pub fn pair_revision_mismatch(peer: &str, revision: u32, this: &str) -> Option<String> {
    (revision != PAIR_REVISION).then(|| {
        format!(
            "{peer} speaks pair revision {revision}; {this} speaks pair revision \
             {PAIR_REVISION}; rebuild both from the same release"
        )
    })
}

/// The text is what a peer on another revision keeps: its status codes may be numbered otherwise.
pub fn names_revision_mismatch(message: &str) -> bool {
    message.contains(" speaks session wire revision ") || message.contains(" speaks pair revision ")
}

/// Such a driver is from before the pair channel, and its build cannot say so itself.
pub fn session_participant_at_pair(
    participant: &str,
    server: &str,
    kind: crate::wire::ServerKind,
) -> String {
    let before = PAIR_SINCE_WIRE_REVISION - 1;
    format!(
        "participant {participant} waits here for a robot session's host, but {server} serves \
         {kind} on the pair channel, on pair revision {PAIR_REVISION} and session wire revision \
         {WIRE_REVISION} ({}): a driver on session wire revision {before} ({}) or earlier dials \
         it as a robot session and times out; rebuild both from the same release",
        wire_revision_name(WIRE_REVISION),
        wire_revision_name(before),
    )
}

/// The robot asks for its device view.
pub const VIEW_DEVICE: &str = "view.device";

/// The robot asks for its device view sealed under its own `k_down`: a board then checks no
/// signature.
pub const VIEW_DEVICE_SEALED: &str = "view.device.sealed";

/// The view comes without its parts, except in the answer to the robot's `DeclareParts`.
pub const VIEW_DEVICE_LEAN: &str = "view.device.lean";

/// The robot takes its realtime parts over the datagram path its host offered in the handshake.
pub const LINK_DATAGRAM: &str = "link.datagram";

/// A release may name the participant its lease preempted, which takes the parts again. The host
/// refuses a hand-back to a participant that does not list this.
pub const LEASE_HANDBACK: &str = "lease.handback";

/// The env server answers a describe.
pub const PAIR_ENV_DESCRIBE: &str = "env.describe";

/// One request may get several replies, which the client reads in order.
pub const PAIR_REPLIES: &str = "replies.several";

/// Every pair server requires it of its clients.
pub const PAIR_PARTS: &str = "replies.parts";

/// The env plays a chunk of ticks for one request and streams them back.
pub const PAIR_ENV_PLAY: &str = "env.play";

/// The env takes the next actions of the chunks it makes itself.
pub const PAIR_ENV_CHUNK: &str = "env.chunk";

/// The model honours `ModelGroup.starts`. A driver whose route may cut a chunk short requires it.
pub const PAIR_MODEL_CHUNK_STARTS: &str = "model.chunk_starts";

pub const PAIR_ENV_FEATURES: &[&str] = &[
    PAIR_ENV_DESCRIBE,
    PAIR_REPLIES,
    PAIR_ENV_PLAY,
    PAIR_ENV_CHUNK,
];

pub const PAIR_MODEL_FEATURES: &[&str] = &[PAIR_REPLIES, PAIR_MODEL_CHUNK_STARTS];

pub const PAIR_CLIENT_FEATURES: &[&str] = &[PAIR_REPLIES, PAIR_PARTS];

pub fn pair_server_features(kind: crate::wire::ServerKind) -> Vec<String> {
    let features = match kind {
        crate::wire::ServerKind::Env => PAIR_ENV_FEATURES,
        crate::wire::ServerKind::Model => PAIR_MODEL_FEATURES,
    };
    features.iter().map(|f| (*f).to_string()).collect()
}

pub fn pair_client_features() -> Vec<String> {
    PAIR_CLIENT_FEATURES
        .iter()
        .map(|f| (*f).to_string())
        .collect()
}

/// What this build implements as a host.
pub const FEATURES: &[&str] = &[
    "auth.sealed",
    VIEW_DEVICE,
    VIEW_DEVICE_SEALED,
    VIEW_DEVICE_LEAN,
    LEASE_HANDBACK,
];

/// Empty: compatible.
pub fn missing_features<'a>(required: &'a [String], supported: &[String]) -> Vec<&'a str> {
    required
        .iter()
        .filter(|feature| !supported.contains(feature))
        .map(String::as_str)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wire_revision_mismatch_names_both_revisions() {
        assert_eq!(
            host_revision_mismatch("the host at 10.0.0.2:7500", WIRE_REVISION),
            None
        );
        assert_eq!(
            host_revision_mismatch("the host at 10.0.0.2:7500", 0).as_deref(),
            Some(
                "the host at 10.0.0.2:7500 speaks session wire revision 0 (four ports: an earlier \
                 0.2 pre-release); this build speaks revision 5 (robot sessions without \
                 lockstep); rebuild both from the same release"
            )
        );
        assert_eq!(
            host_revision_mismatch("the host at 10.0.0.2:7500", 4).as_deref(),
            Some(
                "the host at 10.0.0.2:7500 speaks session wire revision 4 (the pair channel: \
                 0.2.0-alpha.8); this build speaks revision 5 (robot sessions without lockstep); \
                 rebuild both from the same release"
            )
        );
        assert!(participant_revision_mismatch("eye-3", 0).is_some());
        assert_eq!(participant_revision_mismatch("eye-3", WIRE_REVISION), None);
        assert_eq!(
            participant_revision_mismatch("eye-3", 2).as_deref(),
            Some(
                "participant eye-3 speaks session wire revision 2 (declared editions: \
                 0.2.0-alpha.2 to 0.2.0-alpha.7); this host speaks revision 5 (robot sessions \
                 without lockstep); rebuild both from the same release"
            )
        );
        assert_eq!(
            participant_revision_mismatch("eye-3", 6).as_deref(),
            Some(
                "participant eye-3 speaks session wire revision 6 (a later pre-release); this \
                 host speaks revision 5 (robot sessions without lockstep); rebuild both from the \
                 same release"
            )
        );
    }

    #[test]
    fn every_revision_mismatch_reads_as_one_and_nothing_else_does() {
        let mut mismatches = vec![
            pair_revision_mismatch("client driver-1", 2, "server env"),
            pair_revision_mismatch("server env", 0, "this build"),
        ];
        for older in [2, 3, 4] {
            mismatches.push(host_revision_mismatch("the host at 10.0.0.2:7500", older));
            mismatches.push(participant_revision_mismatch("eye-3", older));
        }
        let mut mismatches: Vec<String> = mismatches
            .into_iter()
            .map(|m| m.expect("a mismatch"))
            .collect();
        // As builds on earlier revisions word a refusal of this one.
        for (older, name) in [
            (2, "declared editions"),
            (3, "no lobby"),
            (4, "the pair channel"),
        ] {
            mismatches.push(format!(
                "participant driver-c4264ae8 speaks session wire revision 5 (a later \
                 pre-release); this host speaks revision {older} ({name}); rebuild both from the \
                 same release"
            ));
            mismatches.push(format!(
                "the host at 10.0.0.2:7500 speaks session wire revision 5 (a later pre-release); \
                 this build speaks revision {older} ({name}); rebuild both from the same release"
            ));
        }
        for message in mismatches {
            assert!(names_revision_mismatch(&message), "{message}");
        }
        assert_eq!(
            pair_revision_mismatch("client driver-1", PAIR_REVISION, "server env"),
            None
        );
        for other in [
            "the handshake failed: the address is stale or names another host instance",
            "this device is not enrolled",
            "lease busy: robot arm already has 4 grants",
            &missing_features(&["frame.fixed".into()], &[]).join(", "),
        ] {
            assert!(!names_revision_mismatch(other), "{other}");
        }
    }

    #[test]
    fn this_build_names_every_earlier_revision_and_none_as_later() {
        for earlier in 0..WIRE_REVISION {
            assert_ne!(wire_revision_name(earlier), "a later pre-release");
        }
        assert_eq!(
            wire_revision_name(WIRE_REVISION),
            "robot sessions without lockstep"
        );
        assert_eq!(wire_revision_name(WIRE_REVISION + 1), "a later pre-release");
    }

    #[test]
    fn a_session_participant_at_a_pair_server_hears_both_revisions() {
        assert_eq!(
            session_participant_at_pair("driver-1", "env", crate::wire::ServerKind::Env),
            "participant driver-1 waits here for a robot session's host, but env serves an env \
             on the pair channel, on pair revision 1 and session wire revision 5 (robot sessions \
             without lockstep): a driver on session wire revision 3 (no lobby) or earlier dials it as a \
             robot session and times out; rebuild both from the same release"
        );
    }

    #[test]
    fn a_participant_requiring_an_unsupported_feature_is_incompatible() {
        let supported = vec!["frame.fixed".to_string()];
        assert!(missing_features(&["frame.fixed".into()], &supported).is_empty());
        assert_eq!(
            missing_features(&["merge.blend".into(), "frame.fixed".into()], &supported),
            vec!["merge.blend"]
        );
        assert_eq!(
            FEATURES,
            [
                "auth.sealed",
                "view.device",
                "view.device.sealed",
                "view.device.lean",
                "lease.handback"
            ]
        );
    }
}
