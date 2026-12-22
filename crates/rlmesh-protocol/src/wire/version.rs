//! Protocol identity and the compatibility rule.
//!
//! | Layer | Identifier | Rule |
//! |---|---|---|
//! | Generation | [`GENERATION`]: the key prefix `rlmesh/v2` and the protobuf package `rlmesh.session.v2` | A breaking change is a new generation on new keys, so generations never see each other's traffic. |
//! | Schema | protobuf | Additive only (`pair.proto`, after the freeze: see `docs/release.md`, "Change a frozen protocol"). Unknown fields are ignored; unknown enum values are refused where safety depends on them (`Mode`, `PriorityClass`, `EdgeMode`, dtypes) and ignored elsewhere. |
//! | New meaning | a feature string | A new field that changes how an old field is read is sent only to a peer that lists its feature: an older one skips the field in silence and misreads the old one. |
//! | Reset first | `LockstepReset` | An env server runs a step, a play or a plan only for lanes whose last reset on the connection succeeded, and refuses any other, unrun: a client that reconnects, a second one, or one whose reset failed halfway never steps on into an episode it did not start. |
//! | Unknown on a pair | [`crate::channel`] | An older peer skips a field and runs the call; refuses a request arm, or an operation inside an env or model request, `UNSUPPORTED`, unrun, and keeps the connection; fails the one call an unknown answer arm answers; reads an unknown status as `INVALID_REQUEST`, and an env failure's unknown code as `INTERNAL`, the rest of each kept; refuses an env, by name, over a feature its description requires, a newer table, or an encoding, dtype, channel priority or merge policy in it that it does not know; and never answers an unknown envelope kind or version, so a new one needs a feature. |
//! | Protocol minor | [`PROTOCOL_MINOR`], announced in `Attach` and `AuthorityState` | Monotonic. Any minor talks to any other; new behaviour is a feature string. |
//! | Features | `Attach.supports/requires`, `AuthorityState.supports`, `PartSpec.requires` | Attach fails with `CtlStatus::Incompatible` if the host lacks a feature the participant requires. |
//! | Kind table | [`SPEC_VERSION`], in `DeclareParts` | Additive. A host accepts a robot on any table from 1 up to its own and refuses a newer one. |
//! | Wire revision | [`WIRE_REVISION`], in `HandshakeRequest` and `HandshakeAccept` | Pre-release only. Each side refuses a peer on another revision or none (0). Both refuse with `CtlStatus::Incompatible`, naming both revisions. |
//! | Pair revision | [`PAIR_REVISION`], in a pair's `HandshakeRequest` and `HandshakeAccept` | The pair channel's own revision. A server refuses a request on another with `CtlStatus::Incompatible`; a client refuses such an accept. Both name both revisions. A driver from before the pair ([`PAIR_SINCE_WIRE_REVISION`]) waits for a session host that never answers; the pair server warns of it ([`session_participant_at_pair`]). |

#[allow(unused_imports)]
use crate::prelude::*;

/// The name of the realtime session protocol this build speaks.
pub const PROTOCOL_GENERATION: &str = "rlmesh-realtime-v1";

/// The protocol generation: the `v2` of the key prefix.
pub const GENERATION: u32 = 2;

/// This build's protocol minor (0 at v0.2).
pub const PROTOCOL_MINOR: u32 = 0;

/// The version of the table a robot declares its parts by.
pub const SPEC_VERSION: u32 = 1;

/// The version of the table a Gym env's spaces and tags become parts by, in its description
/// (the rule for changing it is in `rlmesh`'s `lockstep/part_roles.rs`).
pub const ENV_SPEC_VERSION: u32 = 1;

/// This build's session wire revision: which transport and wire a 0.2
/// pre-release speaks, so two builds of one version that cannot talk say so
/// instead of timing out. Bumped on any change that breaks the robot session's
/// wire. 0 on the wire means absent.
pub const WIRE_REVISION: u32 = 4;

/// This build's pair channel revision: sent in a pair `HandshakeRequest` and
/// `HandshakeAccept`, separate from [`WIRE_REVISION`] so the session can change
/// without touching the pair. A client refuses a server on another revision,
/// naming both. Frozen at 0.2.0.
pub const PAIR_REVISION: u32 = 1;

/// The first session wire revision whose builds serve an env on the pair channel. A driver
/// on an earlier one dials a served env as a robot session and waits for its host.
pub const PAIR_SINCE_WIRE_REVISION: u32 = 4;

/// The workflow editions this build knows, oldest first: the names a participant can declare.
pub const WORKFLOW_EDITIONS: &[&str] = &["2026.12"];

const REVISIONS: &[&str] = &[
    "four ports: an earlier 0.2 pre-release",
    "negotiated editions: 0.2.0-alpha.1",
    "declared editions: 0.2.0-alpha.2 to 0.2.0-alpha.7",
    "no lobby",
    "the pair channel",
];

/// What wire revision `revision` is (`"one port"`).
pub fn wire_revision_name(revision: u32) -> &'static str {
    usize::try_from(revision)
        .ok()
        .and_then(|r| REVISIONS.get(r))
        .copied()
        .unwrap_or("a later pre-release")
}

/// Why a participant refuses the host `host` (`"the host at 10.0.0.2:7500"`)
/// whose handshake accept carries `revision`, or `None` when it is this
/// build's.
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

/// Why a host refuses `participant`'s hello carrying `revision` (0: none), or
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

/// Why `this` (`"server env"`) refuses `peer` (`"client driver-1"`), which speaks pair revision
/// `revision`, or `None` when it is this build's.
pub fn pair_revision_mismatch(peer: &str, revision: u32, this: &str) -> Option<String> {
    (revision != PAIR_REVISION).then(|| {
        format!(
            "{peer} speaks pair revision {revision}; {this} speaks pair revision \
             {PAIR_REVISION}; rebuild both from the same release"
        )
    })
}

/// Whether a refusal's `message` is a wire or pair revision mismatch, as every 0.2 release
/// words one. The text is what a peer on another revision keeps: its status codes may be
/// numbered otherwise (`INCOMPATIBLE` is 13 on revision 2, `GROUP_BUSY` here).
pub fn names_revision_mismatch(message: &str) -> bool {
    message.contains(" speaks session wire revision ") || message.contains(" speaks pair revision ")
}

/// Why the pair server `server` serving `kind` cannot serve `participant`, which waits at its
/// address for a robot session's host: such a driver is from before the pair channel, and its
/// build cannot say so itself.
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

/// A robot's `Attach.supports` asks for its device view, which a host
/// listing it publishes on `host/view/{robot}`.
pub const VIEW_DEVICE: &str = "view.device";

/// A robot's `Attach.supports` asks for its device view sealed under its own
/// `k_down` on `p/{robot}/view` (kind 20): a board opens that at a symmetric
/// cipher's cost and checks no signature. A host listing it publishes this view
/// to such a robot in place of the signed one.
pub const VIEW_DEVICE_SEALED: &str = "view.device.sealed";

/// A robot's `Attach.supports` asks for its device view without its parts
/// (`DeviceView.parts` empty), except in the answer to its `DeclareParts`: it
/// declared them, takes the host's normalised form once from that answer, and
/// reads nothing of them in a view after. A host that does not list it sends
/// the parts, which the robot skips unread.
pub const VIEW_DEVICE_LEAN: &str = "view.device.lean";

/// A robot's `Attach.supports` takes its realtime parts over the datagram path
/// its host offered in the handshake (`HandshakeAccept.datagram`): the host
/// lists their routes in its device view, and relays its chunks and samples
/// between those routes and their keys.
pub const LINK_DATAGRAM: &str = "link.datagram";

/// A hand-back: a release that names the participant its lease preempted
/// (`ReleaseLease.to`), which takes the parts again (`LeaseEnd.to`). A holder
/// asks for one only from a host that lists it. A participant lists it in
/// `Attach.supports` to say it resumes a part handed back to it; the host
/// refuses a hand-back to one that does not.
pub const LEASE_HANDBACK: &str = "lease.handback";

/// A robot's `Attach.supports` declares that it runs on the lockstep clock: it
/// advances one step per `l/{robot}` request and waits between them. The roster
/// carries it (`ParticipantInfo.supports`); a robot that does not list it is on
/// the wall clock. It is not a host feature.
pub const CLOCK_LOCKSTEP: &str = "clock.lockstep";

/// A pair env server answers a describe
/// ([`Operation::EnvDescribe`](crate::wire::channel::Operation::EnvDescribe)); a driver that
/// learns an env from it requires it.
pub const PAIR_ENV_DESCRIBE: &str = "env.describe";

/// A pair server may answer one request with several replies (`index`, `last`), and a pair
/// client reads them in order.
pub const PAIR_REPLIES: &str = "replies.several";

/// A pair server may send one answer as several replies
/// ([`ChannelBody::Part`](crate::wire::channel::ChannelBody::Part)), and a pair client joins
/// them. Every pair server requires it: only an answer in parts lets it give up soon on a client
/// that is gone.
pub const PAIR_PARTS: &str = "replies.parts";

/// A pair env server plays a chunk of ticks for one request
/// ([`LockstepOp::Play`](crate::wire::LockstepOp::Play)) and streams them back.
pub const PAIR_ENV_PLAY: &str = "env.play";

/// A pair env server hands an env that chunks itself its next actions
/// ([`LockstepOp::Plan`](crate::wire::LockstepOp::Plan)), and plays such an env's chunks.
pub const PAIR_ENV_CHUNK: &str = "env.chunk";

/// A pair model server honours `ModelGroup.starts`: it drops the actions it recorded for a row
/// from the step the driver says that row's next chunk starts at. A driver whose route may cut a
/// chunk short of what the model returned requires it.
pub const PAIR_MODEL_CHUNK_STARTS: &str = "model.chunk_starts";

/// The features a pair env server of this build states in its accept.
pub const PAIR_ENV_FEATURES: &[&str] = &[
    PAIR_ENV_DESCRIBE,
    PAIR_REPLIES,
    PAIR_ENV_PLAY,
    PAIR_ENV_CHUNK,
];

/// The features a pair model server of this build states in its accept.
pub const PAIR_MODEL_FEATURES: &[&str] = &[PAIR_REPLIES, PAIR_MODEL_CHUNK_STARTS];

/// The features a pair client of this build states in its hello.
pub const PAIR_CLIENT_FEATURES: &[&str] = &[PAIR_REPLIES, PAIR_PARTS];

/// The features a pair server of `kind` in this build states in its accept.
pub fn pair_server_features(kind: crate::wire::ServerKind) -> Vec<String> {
    let features = match kind {
        crate::wire::ServerKind::Env => PAIR_ENV_FEATURES,
        crate::wire::ServerKind::Model => PAIR_MODEL_FEATURES,
    };
    features.iter().map(|f| (*f).to_string()).collect()
}

/// The features a pair client of this build states in its hello.
pub fn pair_client_features() -> Vec<String> {
    PAIR_CLIENT_FEATURES
        .iter()
        .map(|f| (*f).to_string())
        .collect()
}

/// Features this build implements as a host: behaviour added in later minors.
pub const FEATURES: &[&str] = &[
    "auth.sealed",
    VIEW_DEVICE,
    VIEW_DEVICE_SEALED,
    VIEW_DEVICE_LEAN,
    LEASE_HANDBACK,
];

/// The features in `required` that `supported` lacks (empty: compatible).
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
                 0.2 pre-release); this build speaks revision 4 (the pair channel); rebuild both \
                 from the same release"
            )
        );
        assert_eq!(
            host_revision_mismatch("the host at 10.0.0.2:7500", 3).as_deref(),
            Some(
                "the host at 10.0.0.2:7500 speaks session wire revision 3 (no lobby); this build \
                 speaks revision 4 (the pair channel); rebuild both from the same release"
            )
        );
        assert!(participant_revision_mismatch("eye-3", 0).is_some());
        assert_eq!(participant_revision_mismatch("eye-3", WIRE_REVISION), None);
        assert_eq!(
            participant_revision_mismatch("eye-3", 2).as_deref(),
            Some(
                "participant eye-3 speaks session wire revision 2 (declared editions: \
                 0.2.0-alpha.2 to 0.2.0-alpha.7); this host speaks revision 4 (the pair \
                 channel); rebuild both from the same release"
            )
        );
        assert_eq!(
            participant_revision_mismatch("eye-3", 5).as_deref(),
            Some(
                "participant eye-3 speaks session wire revision 5 (a later pre-release); this \
                 host speaks revision 4 (the pair channel); rebuild both from the same release"
            )
        );
    }

    #[test]
    fn every_revision_mismatch_reads_as_one_and_nothing_else_does() {
        let mut mismatches = vec![
            pair_revision_mismatch("client driver-1", 2, "server env"),
            pair_revision_mismatch("server env", 0, "this build"),
        ];
        for older in [2, 3] {
            mismatches.push(host_revision_mismatch("the host at 10.0.0.2:7500", older));
            mismatches.push(participant_revision_mismatch("eye-3", older));
        }
        let mut mismatches: Vec<String> = mismatches
            .into_iter()
            .map(|m| m.expect("a mismatch"))
            .collect();
        // As builds on revisions 2 and 3 word a refusal of this one.
        for (older, name) in [(2, "declared editions"), (3, "no lobby")] {
            mismatches.push(format!(
                "participant driver-c4264ae8 speaks session wire revision 4 (a later \
                 pre-release); this host speaks revision {older} ({name}); rebuild both from the \
                 same release"
            ));
            mismatches.push(format!(
                "the host at 10.0.0.2:7500 speaks session wire revision 4 (a later pre-release); \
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
        assert_eq!(wire_revision_name(WIRE_REVISION), "the pair channel");
        assert_eq!(wire_revision_name(WIRE_REVISION + 1), "a later pre-release");
    }

    #[test]
    fn a_session_participant_at_a_pair_server_hears_both_revisions() {
        assert_eq!(
            session_participant_at_pair("driver-1", "env", crate::wire::ServerKind::Env),
            "participant driver-1 waits here for a robot session's host, but env serves an env \
             on the pair channel, on pair revision 1 and session wire revision 4 (the pair \
             channel): a driver on session wire revision 3 (no lobby) or earlier dials it as a \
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
