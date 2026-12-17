use super::*;
use crate::wire::{Epoch, Fingerprint, KeyBytes};

fn pid(id: &str) -> ParticipantId {
    ParticipantId::new(id).expect("id")
}

fn stream_key(id: u32, version: u32, send: bool, security: Security) -> IssuedKey {
    IssuedKey {
        key_id: id,
        purpose: KeyPurpose::Stream,
        sender: Some(pid("arm")),
        robot: Some(pid("arm")),
        channels: vec![ChannelId(3), ChannelId(4)],
        token: LeaseToken(0),
        version,
        key: KeyBytes([id as u8; 32]),
        send,
        security,
        generation: 1,
    }
}

fn sample(seq: u64) -> Sample {
    Sample {
        channel: ChannelId(3),
        epoch: Epoch(1),
        seq,
        capture_ns: 0,
        publish_ns: 0,
        tick: 0,
        payload: Bytes::from_static(b"wrench!!"),
        applied: None,
    }
}

const KEY: &str = "rlmesh/v2/acme/s/demo/d/arm/ft";

#[test]
fn a_reader_without_the_key_cannot_read_a_sealed_part_and_a_signed_one_still_verifies() {
    for security in [Security::Mac, Security::Seal] {
        let mut robot = Keyring::new(Some(pid("arm")), 1);
        let mut reader = Keyring::new(Some(pid("controller")), 1);
        robot.install(&stream_key(9, 1, true, security), 0);
        reader.install(&stream_key(9, 1, false, security), 0);
        let sealed = robot.seal_sample(KEY, &sample(1), false).expect("seal");
        let clear = sealed.windows(8).any(|w| w == b"wrench!!");
        assert_eq!(clear, security == Security::Mac, "{security:?}");
        let opened = reader.open_sample(KEY, sealed.clone(), &pid("arm"), false);
        assert_eq!(opened.expect("open").payload, sample(1).payload);
        let mut stranger = Keyring::new(Some(pid("viewer")), 1);
        assert!(matches!(
            stranger.open_sample(KEY, sealed.clone(), &pid("arm"), false),
            Err(KeyError::Unknown(9))
        ));
        let mut forged = robot.seal_sample(KEY, &sample(2), false).expect("seal");
        let at = forged.len() - TAG_LEN - 1;
        forged[at] ^= 1;
        assert!(matches!(
            reader.open_sample(KEY, forged, &pid("arm"), false),
            Err(KeyError::Open(OpenError::Auth))
        ));
        let other = robot.seal_sample(KEY, &sample(3), false).expect("seal");
        assert!(matches!(
            reader.open_sample(KEY, other, &pid("gripper"), false),
            Err(KeyError::Scope(_))
        ));
    }
}

#[test]
fn rotation_installs_above_the_floor_then_the_first_newer_message_and_retire_drop_the_old() {
    let mut robot_v1 = Keyring::new(Some(pid("arm")), 1);
    let mut reader = Keyring::new(Some(pid("controller")), 1);
    robot_v1.install(&stream_key(9, 1, true, Security::Mac), 0);
    reader.install(&stream_key(9, 1, false, Security::Mac), 0);
    let old = robot_v1.seal_sample(KEY, &sample(1), false).expect("seal");
    let mut robot_v2 = Keyring::new(Some(pid("arm")), 2);
    let v2 = |send| IssuedKey {
        generation: 2,
        ..stream_key(12, 2, send, Security::Mac)
    };
    assert_eq!(reader.install(&v2(false), 0), Some(false));
    assert_eq!(
        robot_v1.install(&v2(true), 0),
        None,
        "another generation's key"
    );
    assert_eq!(robot_v2.install(&v2(true), 0), Some(true));
    assert!(
        reader
            .open_sample(KEY, old.clone(), &pid("arm"), false)
            .is_ok()
    );
    let new = robot_v2.seal_sample(KEY, &sample(1), false).expect("seal");
    assert!(reader.open_sample(KEY, new, &pid("arm"), false).is_ok());
    let late = robot_v1.seal_sample(KEY, &sample(2), false).expect("seal");
    assert!(matches!(
        reader.open_sample(KEY, late, &pid("arm"), false),
        Err(KeyError::Unknown(9))
    ));
    let ack = reader.apply(
        &KeyDelivery {
            keys: Vec::new(),
            retire_through: vec![9],
        },
        0,
    );
    assert_eq!(ack.retired, vec![9]);
    assert_eq!(
        reader.install(&stream_key(9, 1, false, Security::Mac), 0),
        None
    );
    assert!(reader.holds(12));
}

#[test]
fn a_lease_key_goes_when_its_token_ends_or_never_appears() {
    let command = |id, token| lease_key(id, KeyPurpose::Command, "controller", "arm", token, false);
    let mut edge = Keyring::new(Some(pid("arm")), 1);
    edge.install(&command(20, 5), 0);
    edge.install(&command(21, 6), 0);
    let mut snapshot = crate::authority::Authority::new(
        crate::wire::SessionId::named("demo"),
        crate::authority::AuthorityConfig::default(),
    )
    .snapshot(Vec::new(), 0);
    snapshot.leases.push(crate::wire::Lease {
        channel: ChannelId(3),
        holder: pid("controller"),
        priority: crate::wire::PriorityClass::Model,
        token: LeaseToken(5),
        ttl_ns: 1,
        granted_ns: 0,
        expires_ns: 1,
        binding: Fingerprint::default(),
        key_id: 20,
    });
    edge.observe(&snapshot, 1);
    assert!(edge.holds(20) && edge.holds(21), "21 may still commit");
    snapshot.host_ns += 1;
    edge.observe(&snapshot, UNSEEN_TTL_NS);
    assert!(edge.holds(20) && !edge.holds(21), "21 never appeared");
    let mut stale = snapshot.clone();
    stale.leases.clear();
    stale.host_ns -= 1;
    edge.observe(&stale, UNSEEN_TTL_NS);
    assert!(edge.holds(20));
    snapshot.leases.clear();
    snapshot.host_ns += 1;
    edge.observe(&snapshot, UNSEEN_TTL_NS);
    assert!(!edge.holds(20), "20's token ended");
}

#[test]
fn each_subscription_gets_every_sample_once_and_a_newer_key_restarts_it() {
    let mut robot = Keyring::new(Some(pid("arm")), 1);
    let mut reader = Keyring::new(Some(pid("controller")), 1);
    robot.install(&stream_key(9, 1, true, Security::Mac), 0);
    reader.install(&stream_key(9, 1, false, Security::Mac), 0);
    let msg = robot.seal_sample(KEY, &sample(1), false).expect("seal");
    let mut subscriptions = [StreamWindows::default(), StreamWindows::default()];
    let open = |reader: &mut Keyring, windows: &mut StreamWindows, msg: &[u8]| {
        let (opening, version) =
            reader.begin_open_stream(msg, &pid("arm"), ChannelId(3), false, windows)?;
        opening.finish(KEY, &mut msg.to_vec())?;
        let restarted = windows
            .commit(opening.header(), version)
            .map_err(OpenError::from)?;
        reader.opened(opening.header())?;
        Ok::<_, KeyError>(restarted)
    };
    for windows in &mut subscriptions {
        assert!(!open(&mut reader, windows, &msg).expect("each gets it"));
        assert!(
            matches!(
                open(&mut reader, windows, &msg),
                Err(KeyError::Open(OpenError::Replayed(_)))
            ),
            "a repeat"
        );
    }
    let v2 = IssuedKey {
        generation: 2,
        ..stream_key(12, 2, true, Security::Mac)
    };
    let mut restarted = Keyring::new(Some(pid("arm")), 2);
    restarted.install(&v2, 0);
    reader.install(&IssuedKey { send: false, ..v2 }, 0);
    let msg = restarted.seal_sample(KEY, &sample(1), false).expect("seal");
    assert!(open(&mut reader, &mut subscriptions[0], &msg).expect("newer key"));
}

#[test]
fn a_delayed_recovery_never_brings_back_an_ended_lease_key() {
    let key = IssuedKey {
        security: Security::Seal,
        ..lease_key(30, KeyPurpose::Command, "controller", "arm", 5, true)
    };
    let mut holder = Keyring::new(Some(pid("controller")), 1);
    assert_eq!(holder.install(&key, 0), Some(true));
    let chunk = chunk(5, ChannelId(3), "controller");
    let first = holder.seal_chunk(KEY, &pid("arm"), &chunk).expect("seal");
    let mut snapshot = crate::authority::Authority::new(
        crate::wire::SessionId::named("demo"),
        crate::authority::AuthorityConfig::default(),
    )
    .snapshot(Vec::new(), 0);
    let lease = crate::wire::Lease {
        channel: ChannelId(3),
        holder: pid("controller"),
        priority: crate::wire::PriorityClass::Model,
        token: LeaseToken(5),
        ttl_ns: 1,
        granted_ns: 0,
        expires_ns: 1,
        binding: Fingerprint::default(),
        key_id: 30,
    };
    snapshot.leases.push(lease);
    holder.observe(&snapshot, 1);
    snapshot.leases.clear();
    snapshot.revision += 1;
    holder.observe(&snapshot, 2);
    assert!(!holder.holds(30));
    assert_eq!(holder.install(&key, 3), None);
    assert!(matches!(
        holder.seal_chunk(KEY, &pid("arm"), &chunk),
        Err(KeyError::NoKey(_))
    ));
    assert_eq!(Header::parse(&first).expect("header").seq, 1);
}

fn lease_key(
    id: u32,
    purpose: KeyPurpose,
    sender: &str,
    robot: &str,
    token: u64,
    send: bool,
) -> IssuedKey {
    IssuedKey {
        key_id: id,
        purpose,
        sender: Some(pid(sender)),
        robot: Some(pid(robot)),
        channels: vec![ChannelId(3)],
        token: LeaseToken(token),
        version: 0,
        key: KeyBytes([id as u8; 32]),
        send,
        security: Security::Mac,
        generation: 1,
    }
}

fn estop_key(send: bool) -> IssuedKey {
    IssuedKey {
        robot: None,
        channels: Vec::new(),
        ..lease_key(40, KeyPurpose::Estop, "controller", "controller", 0, send)
    }
}

fn chunk(token: u64, channel: ChannelId, source: &str) -> ActionChunk {
    ActionChunk {
        channel,
        epoch: Epoch(1),
        lease_token: LeaseToken(token),
        seq: 1,
        source: pid(source),
        binding: Fingerprint::default(),
        based_on: Vec::new(),
        t0_ns: 0,
        dt_ns: 1,
        replace_from_ns: 0,
        valid_until_ns: 1,
        count: 1,
        actions: Bytes::from_static(b"a"),
        publish_ns: 0,
        tick: 0,
    }
}

fn view(revision: u64, members: &[(&str, u32)], tokens: &[u64]) -> crate::wire::DeviceView {
    let state = crate::authority::Authority::new(
        crate::wire::SessionId::named("demo"),
        crate::authority::AuthorityConfig::default(),
    )
    .snapshot(Vec::new(), 0);
    let mut view = crate::wire::DeviceView::of(&state, &pid("arm"));
    view.revision = revision;
    view.members = members
        .iter()
        .map(|(id, generation)| crate::wire::view::Member {
            id: pid(id),
            generation: *generation,
        })
        .collect();
    view.leases = tokens
        .iter()
        .map(|token| crate::wire::Lease {
            channel: ChannelId(3),
            holder: pid("controller"),
            priority: crate::wire::PriorityClass::Model,
            token: LeaseToken(*token),
            ttl_ns: 1,
            granted_ns: 0,
            expires_ns: 1,
            binding: Fingerprint::default(),
            key_id: 0,
        })
        .collect();
    view
}

fn seq(sealed: &[u8]) -> u64 {
    Header::parse(sealed).expect("header").seq
}

#[test]
fn retiring_a_version_leaves_another_robots_slot_alone() {
    let mut reader = Keyring::new(Some(pid("controller")), 1);
    let other = IssuedKey {
        robot: Some(pid("gripper")),
        ..stream_key(10, 1, false, Security::Mac)
    };
    reader.install(&stream_key(9, 1, false, Security::Mac), 0);
    reader.install(&other, 0);
    reader.retire(9);
    assert!(!reader.holds(9));
    assert!(reader.holds(10), "the same parts of another robot");
}

#[test]
fn a_stream_repeat_is_refused_before_its_tag_is_checked() {
    let mut robot = Keyring::new(Some(pid("arm")), 1);
    let mut reader = Keyring::new(Some(pid("controller")), 1);
    robot.install(&stream_key(9, 1, true, Security::Mac), 0);
    reader.install(&stream_key(9, 1, false, Security::Mac), 0);
    let msg = robot.seal_sample(KEY, &sample(1), false).expect("seal");
    let mut windows = StreamWindows::default();
    let (opening, version) = reader
        .begin_open_stream(&msg, &pid("arm"), ChannelId(3), false, &windows)
        .expect("the first");
    windows.commit(opening.header(), version).expect("commit");
    assert!(matches!(
        reader.begin_open_stream(&msg, &pid("arm"), ChannelId(3), false, &windows),
        Err(KeyError::Open(OpenError::Replayed(_)))
    ));
}

#[test]
fn a_second_key_of_the_same_version_keeps_the_first_keys_replay_window() {
    let header = |key_id| Header {
        encrypted: false,
        kind: Kind::Sample,
        key_id,
        seq: 1,
    };
    let mut windows = StreamWindows::default();
    assert_eq!(windows.commit(&header(9), 1), Ok(false));
    assert_eq!(windows.commit(&header(10), 1), Ok(false));
    assert_eq!(
        windows.check(&header(9)),
        Err(crate::crypto::replay::Replayed(1)),
        "still a repeat"
    );
    assert_eq!(windows.commit(&header(11), 2), Ok(true));
    assert!(windows.check(&header(9)).is_ok());
}

#[test]
fn redelivering_a_held_key_keeps_its_sender_and_counters() {
    let key = lease_key(30, KeyPurpose::Command, "controller", "arm", 5, true);
    let mut holder = Keyring::new(Some(pid("controller")), 1);
    assert_eq!(holder.install(&key, 0), Some(true));
    let good = chunk(5, ChannelId(3), "controller");
    let first = holder.seal_chunk(KEY, &pid("arm"), &good).expect("seal");
    assert_eq!(holder.install(&key, 1), Some(true), "a repeat delivery");
    let second = holder.seal_chunk(KEY, &pid("arm"), &good).expect("seal");
    assert_eq!((seq(&first), seq(&second)), (1, 2), "no nonce is reused");
}

#[test]
fn a_held_key_switches_to_sending_only_when_told_and_only_with_the_same_bytes() {
    let receiving = lease_key(30, KeyPurpose::Command, "controller", "arm", 5, false);
    let sending = IssuedKey {
        send: true,
        ..receiving.clone()
    };
    let mut holder = Keyring::new(Some(pid("controller")), 1);
    assert_eq!(holder.install(&receiving, 0), Some(false));
    assert_eq!(
        holder.install(&receiving, 1),
        Some(false),
        "still receiving"
    );
    let forged = IssuedKey {
        key: KeyBytes([99; 32]),
        ..sending.clone()
    };
    assert_eq!(holder.install(&forged, 2), None, "other bytes");
    assert_eq!(holder.install(&sending, 3), Some(true));
}

#[test]
fn a_delivery_that_changes_a_held_keys_scope_is_refused() {
    let key = lease_key(30, KeyPurpose::Command, "controller", "arm", 5, false);
    let moved = IssuedKey {
        token: LeaseToken(6),
        ..key.clone()
    };
    let mut edge = Keyring::new(Some(pid("arm")), 1);
    edge.install(&key, 0);
    assert_eq!(edge.install(&moved, 1), None);
}

#[test]
fn a_version_below_the_newest_seen_is_refused_though_above_the_floor() {
    let mut reader = Keyring::new(Some(pid("controller")), 1);
    assert_eq!(
        reader.install(&stream_key(12, 3, false, Security::Mac), 0),
        Some(false)
    );
    assert_eq!(
        reader.install(&stream_key(11, 2, false, Security::Mac), 0),
        None
    );
    assert!(!reader.holds(11));
}

#[test]
fn a_retired_lease_key_is_never_installed_again() {
    let key = lease_key(20, KeyPurpose::Command, "controller", "arm", 5, false);
    let mut edge = Keyring::new(Some(pid("arm")), 1);
    edge.install(&key, 0);
    edge.retire(20);
    assert!(!edge.holds(20));
    assert_eq!(edge.install(&key, 1), None);
}

#[test]
fn only_a_newer_generation_of_this_participant_ends_its_keys_and_for_good() {
    let command = lease_key(20, KeyPurpose::Command, "controller", "arm", 5, false);
    let mut edge = Keyring::new(Some(pid("arm")), 2);
    edge.install(&command, 0);
    edge.install(&stream_key(9, 1, false, Security::Mac), 0);
    edge.observe(&view(1, &[("arm", 1)], &[5]), 1);
    assert!(edge.holds(20) && edge.holds(9), "an older generation");
    edge.observe(&view(2, &[("arm", 2)], &[5]), 2);
    assert!(edge.holds(20) && edge.holds(9), "this generation");
    edge.observe(&view(3, &[("arm", 3)], &[5]), 3);
    assert!(!edge.holds(20) && !edge.holds(9), "a newer one");
    assert_eq!(edge.install(&command, 4), None, "never brought back");
}

#[test]
fn an_estop_key_lives_exactly_while_its_senders_generation_does() {
    let mut edge = Keyring::new(Some(pid("arm")), 1);
    edge.install(&estop_key(false), 0);
    edge.observe(&view(1, &[("controller", 1)], &[]), UNSEEN_TTL_NS);
    assert!(edge.holds(40), "the sender's generation is in effect");
    edge.observe(&view(2, &[("controller", 2)], &[]), UNSEEN_TTL_NS);
    assert!(!edge.holds(40), "it was superseded");
}

#[test]
fn sends_stream_needs_a_sending_stream_key_covering_the_part() {
    let mut robot = Keyring::new(Some(pid("arm")), 1);
    assert!(!robot.sends_stream(ChannelId(3)), "no key");
    robot.install(&stream_key(9, 1, false, Security::Mac), 0);
    assert!(!robot.sends_stream(ChannelId(3)), "only receiving");
    robot.install(
        &IssuedKey {
            channels: vec![ChannelId(5)],
            ..lease_key(30, KeyPurpose::Command, "arm", "arm", 5, true)
        },
        0,
    );
    assert!(!robot.sends_stream(ChannelId(5)), "not a stream key");
    robot.install(&stream_key(9, 1, true, Security::Mac), 0);
    assert!(robot.sends_stream(ChannelId(3)));
    assert!(!robot.sends_stream(ChannelId(6)), "another part");
}

#[test]
fn the_lowest_id_among_equal_versions_is_the_one_sent_under() {
    let mut holder = Keyring::new(Some(pid("controller")), 1);
    for id in [21, 20, 22] {
        holder.install(
            &lease_key(id, KeyPurpose::Command, "controller", "arm", 5, true),
            0,
        );
    }
    let request = LockstepRequest {
        request_id: 1,
        op: crate::wire::LockstepOp::Probe,
    };
    let sealed = holder
        .seal_lockstep_request(KEY, &pid("arm"), LeaseToken(5), &request)
        .expect("seal");
    assert_eq!(Header::parse(&sealed).expect("header").key_id, 20);
}

#[test]
fn a_two_phase_open_checks_the_stream_key_against_its_robot_and_part() {
    let mut robot = Keyring::new(Some(pid("arm")), 1);
    let mut reader = Keyring::new(Some(pid("controller")), 1);
    robot.install(&stream_key(9, 1, true, Security::Mac), 0);
    reader.install(&stream_key(9, 1, false, Security::Mac), 0);
    let msg = robot.seal_sample(KEY, &sample(1), false).expect("seal");
    let windows = StreamWindows::default();
    let sample_of = |who: &str, channel| reader.begin_open_sample(&msg, &pid(who), channel, false);
    let stream_of =
        |who: &str, channel| reader.begin_open_stream(&msg, &pid(who), channel, false, &windows);
    assert!(sample_of("arm", ChannelId(3)).is_ok());
    assert!(stream_of("arm", ChannelId(4)).is_ok());
    for (who, channel) in [("gripper", ChannelId(3)), ("arm", ChannelId(5))] {
        assert!(
            matches!(sample_of(who, channel), Err(KeyError::Scope(_))),
            "{who} {channel}"
        );
        assert!(
            matches!(stream_of(who, channel), Err(KeyError::Scope(_))),
            "{who} {channel}"
        );
    }
}

#[test]
fn a_chunk_is_sealed_only_under_the_command_key_of_its_robot_token_and_part() {
    let mut holder = Keyring::new(Some(pid("controller")), 1);
    holder.install(
        &lease_key(30, KeyPurpose::Command, "controller", "arm", 5, true),
        0,
    );
    let good = chunk(5, ChannelId(3), "controller");
    assert!(holder.seal_chunk(KEY, &pid("arm"), &good).is_ok());
    for (robot, bad) in [
        ("gripper", good.clone()),
        ("arm", chunk(6, ChannelId(3), "controller")),
        ("arm", chunk(5, ChannelId(4), "controller")),
    ] {
        assert!(
            matches!(
                holder.seal_chunk(KEY, &pid(robot), &bad),
                Err(KeyError::NoKey(_))
            ),
            "{robot} {bad:?}"
        );
    }
}

#[test]
fn a_chunk_opens_only_under_a_key_for_this_robot_matching_its_part_token_and_source() {
    let key = lease_key(30, KeyPurpose::Command, "controller", "arm", 5, false);
    let mut edge = Keyring::new(Some(pid("arm")), 1);
    let mut other = Keyring::new(Some(pid("gripper")), 1);
    edge.install(&key, 0);
    other.install(&key, 0);
    let mut forger = SealSender::new(
        30,
        Key::from_bytes([30; 32]),
        kinds(KeyPurpose::Command),
        Security::Mac,
    );
    let mut seal = |chunk: &ActionChunk| {
        let body = codec::encode_chunk(chunk).expect("encode").to_vec();
        forger.seal(Kind::ActionChunk, KEY, &body).expect("seal")
    };
    let good = chunk(5, ChannelId(3), "controller");
    assert_eq!(edge.open_chunk(KEY, seal(&good)).expect("in scope"), good);
    assert!(
        matches!(other.open_chunk(KEY, seal(&good)), Err(KeyError::Scope(_))),
        "another robot's key"
    );
    for bad in [
        chunk(5, ChannelId(4), "controller"),
        chunk(6, ChannelId(3), "controller"),
        chunk(5, ChannelId(3), "mallory"),
    ] {
        assert!(
            matches!(edge.open_chunk(KEY, seal(&bad)), Err(KeyError::Scope(_))),
            "{bad:?}"
        );
    }
}

#[test]
fn a_sample_is_sealed_only_under_a_stream_key_of_this_robot() {
    let mut robot = Keyring::new(Some(pid("arm")), 1);
    let another = IssuedKey {
        robot: Some(pid("gripper")),
        ..stream_key(9, 1, true, Security::Mac)
    };
    assert_eq!(robot.install(&another, 0), Some(true));
    assert!(matches!(
        robot.seal_sample(KEY, &sample(1), false),
        Err(KeyError::NoKey(_))
    ));
}

#[test]
fn a_lockstep_request_travels_under_its_robots_command_key_of_that_token() {
    let key = |send| lease_key(30, KeyPurpose::Command, "controller", "arm", 5, send);
    let mut holder = Keyring::new(Some(pid("controller")), 1);
    let mut edge = Keyring::new(Some(pid("arm")), 1);
    let mut other = Keyring::new(Some(pid("gripper")), 1);
    holder.install(&key(true), 0);
    edge.install(&key(false), 0);
    other.install(&key(false), 0);
    let request = LockstepRequest {
        request_id: 1,
        op: crate::wire::LockstepOp::Probe,
    };
    let sealed = holder
        .seal_lockstep_request(KEY, &pid("arm"), LeaseToken(5), &request)
        .expect("seal");
    assert_eq!(
        edge.open_lockstep_request(KEY, sealed.clone())
            .expect("open"),
        (request.clone(), LeaseToken(5))
    );
    assert!(
        matches!(
            other.open_lockstep_request(KEY, sealed),
            Err(KeyError::Scope(_))
        ),
        "another robot's key"
    );
    for (robot, token) in [("gripper", 5), ("arm", 6)] {
        assert!(
            matches!(
                holder.seal_lockstep_request(KEY, &pid(robot), LeaseToken(token), &request),
                Err(KeyError::NoKey(_))
            ),
            "{robot} {token}"
        );
    }
}

#[test]
fn a_lockstep_response_travels_under_this_robots_reply_key_of_that_token() {
    let key = |send| lease_key(31, KeyPurpose::LockstepReply, "arm", "arm", 5, send);
    let mut edge = Keyring::new(Some(pid("arm")), 1);
    let mut holder = Keyring::new(Some(pid("controller")), 1);
    edge.install(&key(true), 0);
    edge.install(
        &lease_key(32, KeyPurpose::LockstepReply, "arm", "gripper", 7, true),
        0,
    );
    holder.install(&key(false), 0);
    let response = LockstepResponse {
        request_id: 1,
        result: crate::wire::LockstepResult::Probe,
    };
    let mut seal = || {
        edge.seal_lockstep_response(KEY, LeaseToken(5), &response)
            .expect("seal")
    };
    let (good, robot, token) = (seal(), seal(), seal());
    assert_eq!(
        holder
            .open_lockstep_response(KEY, good, &pid("arm"), LeaseToken(5))
            .expect("open"),
        response
    );
    assert!(matches!(
        holder.open_lockstep_response(KEY, robot, &pid("gripper"), LeaseToken(5)),
        Err(KeyError::Scope(_))
    ));
    assert!(matches!(
        holder.open_lockstep_response(KEY, token, &pid("arm"), LeaseToken(6)),
        Err(KeyError::Scope(_))
    ));
    for token in [6, 7] {
        assert!(
            matches!(
                edge.seal_lockstep_response(KEY, LeaseToken(token), &response),
                Err(KeyError::NoKey(_))
            ),
            "{token}"
        );
    }
}

#[test]
fn an_estop_signal_opens_only_as_coming_from_its_keys_sender() {
    let mut member = Keyring::new(Some(pid("controller")), 1);
    let mut edge = Keyring::new(Some(pid("arm")), 1);
    member.install(&estop_key(true), 0);
    edge.install(&estop_key(false), 0);
    let signal = EstopSignal {
        reason: "stop".into(),
        sent_ns: 1,
    };
    let good = member.seal_estop(KEY, &signal).expect("seal");
    assert_eq!(
        edge.open_estop(KEY, good, &pid("controller"))
            .expect("open"),
        signal
    );
    let forged = member.seal_estop(KEY, &signal).expect("seal");
    assert!(matches!(
        edge.open_estop(KEY, forged, &pid("mallory")),
        Err(KeyError::Scope(_))
    ));
}

#[test]
fn a_keyrings_debug_output_never_shows_a_keys_bytes() {
    let secret = [0xa7; 32];
    let key = IssuedKey {
        key: KeyBytes(secret),
        ..stream_key(9, 1, true, Security::Mac)
    };
    let mut ring = Keyring::new(Some(pid("arm")), 1);
    ring.install(&key, 0);
    crate::crypto::assert_redacted(&ring, &secret);
    crate::crypto::assert_redacted(&key, &secret);
    crate::crypto::assert_redacted(&KeyBytes(secret), &secret);
}

#[test]
fn a_lockstep_response_in_segments_opens_as_the_one_sealed_and_only_once() {
    let slab = Bytes::from((0..20_000).map(|i| i as u8).collect::<Vec<_>>());
    let response = LockstepResponse {
        request_id: 1,
        result: crate::wire::LockstepResult::Frame(slab.clone()),
    };
    for security in [Security::Mac, Security::Seal] {
        let key = |send| IssuedKey {
            security,
            ..lease_key(31, KeyPurpose::LockstepReply, "arm", "arm", 5, send)
        };
        let mut edge = Keyring::new(Some(pid("arm")), 1);
        let mut holder = Keyring::new(Some(pid("controller")), 1);
        edge.install(&key(true), 0);
        holder.install(&key(false), 0);

        let segments = edge
            .seal_lockstep_response_segments(KEY, LeaseToken(5), &response)
            .expect("seal");
        assert_eq!(
            segments.iter().any(|s| s.as_ptr() == slab.as_ptr()),
            security == Security::Mac
        );
        let joined = segments.concat();
        let arrived: Vec<&[u8]> = joined.chunks(7000).collect();
        let mut open = |msg: &[&[u8]]| {
            holder.open_lockstep_response_segments(KEY, msg, &pid("arm"), LeaseToken(5))
        };
        let mut changed = joined.clone();
        changed[joined.len() / 2] ^= 1;
        assert!(matches!(
            open(&changed.chunks(7000).collect::<Vec<_>>()),
            Err(KeyError::Open(OpenError::Auth))
        ));
        assert_eq!(open(&arrived).expect("open"), response);
        assert!(matches!(
            open(&arrived),
            Err(KeyError::Open(OpenError::Replayed(_)))
        ));
        for (robot, token) in [("gripper", 5), ("arm", 6)] {
            let sealed = edge
                .seal_lockstep_response_segments(KEY, LeaseToken(5), &response)
                .expect("seal")
                .concat();
            assert!(
                matches!(
                    holder.open_lockstep_response_segments(
                        KEY,
                        &sealed.chunks(7000).collect::<Vec<_>>(),
                        &pid(robot),
                        LeaseToken(token)
                    ),
                    Err(KeyError::Scope(_))
                ),
                "{robot} {token}"
            );
        }

        let again = edge
            .seal_lockstep_response(KEY, LeaseToken(5), &response)
            .expect("seal");
        assert_eq!(
            holder
                .open_lockstep_response(KEY, again, &pid("arm"), LeaseToken(5))
                .expect("open"),
            response
        );
    }
}
