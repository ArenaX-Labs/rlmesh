use alloc::collections::BTreeMap;

use crate::wire::{
    ClockMode, CtlStatus, LastStop, LeaseEnd, PriorityClass, Reason, ReasonCode, SessionId,
};

use super::*;

const MS: i64 = 1_000_000;

fn me() -> ParticipantId {
    ParticipantId::new("web-1").expect("id")
}

fn lease(holder: &str, token: u64, expires_ns: i64) -> Lease {
    Lease {
        channel: ChannelId(3),
        holder: ParticipantId::new(holder).expect("id"),
        priority: PriorityClass::Operator,
        token: LeaseToken(token),
        ttl_ns: 250 * MS as u64,
        granted_ns: 0,
        expires_ns,
        binding: Fingerprint::from(7),
        key_id: 0,
    }
}

fn snapshot(revision: u64, host_ns: i64, mode: Mode, leases: Vec<Lease>) -> AuthoritySnapshot {
    AuthoritySnapshot {
        session: SessionId::named("lease"),
        epoch: Epoch(1),
        revision,
        mode,
        estop_latched: false,
        roster: Vec::new(),
        leases,
        clocks: Vec::new(),
        host_ns,
        parts: Vec::new(),
        protocol_minor: 0,
        supports: Vec::new(),
        clock_mode: ClockMode::Wall,
        tick_ns: 0,
        bindings: Vec::new(),
        contract: BTreeMap::new(),
        demands: Vec::new(),
        mode_reason: Reason::default(),
        ended: Vec::new(),
        last_stop: LastStop::default(),
        held: Vec::new(),
        left: Vec::new(),
    }
}

fn granted(client: &mut LeaseClient, clock: Option<&OffsetEstimate>) {
    let verb = client.request(Fingerprint::from(7), None, 0);
    assert!(
        matches!(verb, Command::GrantLease { ref channels, .. } if channels == &[ChannelId(3)])
    );
    let reply = CtlReply {
        request_id: 0,
        result: Ok(()),
        state: snapshot(5, 0, Mode::Active, vec![lease("web-1", 9, 1_000 * MS)]),
        leases: vec![lease("web-1", 9, 1_000 * MS)],
        keys: Vec::new(),
    };
    assert!(client.on_reply(&reply, clock, MS));
}

fn clock() -> OffsetEstimate {
    OffsetEstimate {
        offset_ns: 100 * MS,
        error_ns: MS as u64,
        rtt_ns: 0,
        sample_ns: 0,
    }
}

#[test]
fn the_deadline_is_a_conservative_lower_bound_of_the_host_expiry() {
    let mut client = LeaseClient::new(me(), ChannelId(3), 50 * MS);
    granted(&mut client, None);
    assert_eq!(client.deadline_ns(), Some(250 * MS));
    let mut mapped = LeaseClient::new(me(), ChannelId(3), 50 * MS);
    granted(&mut mapped, Some(&clock()));
    assert_eq!(mapped.deadline_ns(), Some(899 * MS));
    assert_eq!(mapped.state(800 * MS), LeaseState::Held);
    assert_eq!(mapped.state(860 * MS), LeaseState::Expiring);
    assert_eq!(mapped.state(899 * MS), LeaseState::Expired);
}

#[test]
fn renewals_move_the_deadline_forward_but_never_resurrect_an_expired_lease() {
    let mut client = LeaseClient::new(me(), ChannelId(3), 0);
    granted(&mut client, Some(&clock()));
    let renewed = snapshot(6, 1, Mode::Active, vec![lease("web-1", 9, 1_200 * MS)]);
    assert_eq!(
        client.on_snapshot(&renewed, Some(&clock()), 500 * MS),
        Some(LeaseChange::Renewed)
    );
    assert_eq!(client.deadline_ns(), Some(1_099 * MS));
    let stale = snapshot(6, 0, Mode::Active, vec![lease("web-1", 9, 1_000 * MS)]);
    assert_eq!(client.on_snapshot(&stale, Some(&clock()), 600 * MS), None);
    assert_eq!(client.deadline_ns(), Some(1_099 * MS));
    assert_eq!(client.state(1_100 * MS), LeaseState::Expired);
    let late = snapshot(7, 2, Mode::Active, vec![lease("web-1", 9, 5_000 * MS)]);
    assert_eq!(client.on_snapshot(&late, Some(&clock()), 1_101 * MS), None);
    assert_eq!(client.state(1_101 * MS), LeaseState::Expired);
    assert_eq!(
        client.chunk(
            Bytes::from_static(&[0; 8]),
            1,
            0,
            0,
            0,
            Vec::new(),
            1_101 * MS
        ),
        Err(LeaseError::Expired)
    );
    assert_eq!(
        client.release(),
        Some(Command::ReleaseLease {
            channels: vec![ChannelId(3)],
            token: LeaseToken(9),
            to: None,
        })
    );
}

#[test]
fn a_lease_that_expired_locally_is_revoked_once_the_host_ends_it() {
    let mut client = LeaseClient::new(me(), ChannelId(3), 0);
    granted(&mut client, None);
    assert_eq!(client.state(300 * MS), LeaseState::Expired);
    let still = snapshot(6, 1, Mode::Active, vec![lease("web-1", 9, 1_000 * MS)]);
    assert_eq!(client.on_snapshot(&still, None, 301 * MS), None);
    assert_eq!(client.state(301 * MS), LeaseState::Expired);
    let lapsed = snapshot(7, 2, Mode::Safe, Vec::new());
    assert_eq!(
        client.on_snapshot(&lapsed, None, 400 * MS),
        Some(LeaseChange::Revoked("lapsed: the session is SAFE".into()))
    );
    assert!(matches!(client.state(400 * MS), LeaseState::Revoked { .. }));
    assert_eq!(client.token(), LeaseToken(9));
}

#[test]
fn preemption_lapse_and_a_new_epoch_revoke() {
    let mut preempted = LeaseClient::new(me(), ChannelId(3), 0);
    granted(&mut preempted, None);
    let safety = Lease {
        priority: PriorityClass::Safety,
        ..lease("supervisor", 10, 2_000 * MS)
    };
    let change = preempted.on_snapshot(&snapshot(6, 1, Mode::Active, vec![safety]), None, 10 * MS);
    assert!(
        matches!(change, Some(LeaseChange::Revoked(ref r)) if r.contains("preempted by supervisor"))
    );
    assert_eq!(preempted.token(), LeaseToken(9));
    assert!(matches!(
        preempted.chunk(Bytes::from_static(&[0; 8]), 1, 0, 0, 0, Vec::new(), 11 * MS),
        Err(LeaseError::NotHeld("revoked"))
    ));

    let mut lapsed = LeaseClient::new(me(), ChannelId(3), 0);
    granted(&mut lapsed, None);
    let change = lapsed.on_snapshot(&snapshot(6, 1, Mode::Safe, Vec::new()), None, 10 * MS);
    assert_eq!(
        change,
        Some(LeaseChange::Revoked("lapsed: the session is SAFE".into()))
    );

    let mut told = LeaseClient::new(me(), ChannelId(3), 0);
    granted(&mut told, None);
    let mut ended = snapshot(6, 1, Mode::Safe, Vec::new());
    ended.ended.push(LeaseEnd {
        lease: lease("web-1", 9, 1_000 * MS),
        reason: Reason {
            code: ReasonCode::HeartbeatLapse,
            by: "web-1".into(),
            ..Reason::default()
        },
        by: None,
        to: None,
    });
    assert_eq!(
        told.on_snapshot(&ended, None, 10 * MS),
        Some(LeaseChange::Revoked("HEARTBEAT_LAPSE by web-1".into()))
    );

    let mut epoch = LeaseClient::new(me(), ChannelId(3), 0);
    granted(&mut epoch, None);
    let mut next = snapshot(6, 1, Mode::Active, vec![lease("web-1", 9, 1_000 * MS)]);
    next.epoch = Epoch(2);
    assert!(matches!(
        epoch.on_snapshot(&next, None, 10 * MS),
        Some(LeaseChange::Revoked(_))
    ));
}

#[test]
fn chunks_carry_the_fence_and_seqs_increase_per_token() {
    let mut client = LeaseClient::new(me(), ChannelId(3), 0);
    let refused = client.chunk(Bytes::new(), 0, 0, 0, 0, Vec::new(), 0);
    assert_eq!(refused, Err(LeaseError::NotHeld("idle")));
    granted(&mut client, None);
    let a = client
        .chunk(Bytes::from_static(&[1; 8]), 1, 5, 0, 9, Vec::new(), 2 * MS)
        .expect("held");
    let b = client
        .chunk(Bytes::from_static(&[2; 8]), 1, 6, 0, 10, Vec::new(), 3 * MS)
        .expect("held");
    assert_eq!((a.seq, b.seq), (1, 2));
    assert_eq!(a.lease_token, LeaseToken(9));
    assert_eq!(a.binding, Fingerprint::from(7));
    assert_eq!(a.source, me());
    assert_eq!(
        (a.epoch, a.replace_from_ns, a.publish_ns),
        (Epoch(1), 5, 2 * MS)
    );
    assert_eq!(client.forget(), LeaseToken(9));
    assert_eq!(client.state(4 * MS), LeaseState::Idle);
}

#[test]
fn a_refusal_is_terminal_until_the_next_request() {
    let mut client = LeaseClient::new(me(), ChannelId(3), 0);
    client.request(Fingerprint::from(7), None, 0);
    let reply = CtlReply {
        request_id: 0,
        result: Err(CtlError::new(CtlStatus::LeaseBusy, "held by safety")),
        state: snapshot(5, 0, Mode::Active, Vec::new()),
        leases: Vec::new(),
        keys: Vec::new(),
    };
    assert!(!client.on_reply(&reply, None, MS));
    assert!(
        matches!(client.state(MS), LeaseState::Refused { ref error } if error.status == CtlStatus::LeaseBusy)
    );
    assert_eq!(client.release(), None);
}

#[test]
fn a_group_is_granted_all_or_none_and_released_per_token() {
    let mut group = LeaseGroup::new(&me(), &[ChannelId(3), ChannelId(4)], 0);
    let verb = group.request(Fingerprint::from(7), None, 0);
    assert!(
        matches!(verb, Command::GrantLease { ref channels, .. } if channels == &[ChannelId(3), ChannelId(4)])
    );
    let other = Lease {
        channel: ChannelId(4),
        ..lease("web-1", 9, 1_000 * MS)
    };
    let both = vec![lease("web-1", 9, 1_000 * MS), other.clone()];
    let reply = CtlReply {
        request_id: 0,
        result: Ok(()),
        state: snapshot(5, 0, Mode::Active, both.clone()),
        leases: both,
        keys: Vec::new(),
    };
    assert!(group.on_reply(&reply, None, MS));
    assert!(group.holds_all(2 * MS));
    let safety = Lease {
        priority: PriorityClass::Safety,
        ..lease("supervisor", 10, 2_000 * MS)
    };
    let changes = group.on_snapshot(
        &snapshot(6, 1, Mode::Active, vec![safety.clone(), other]),
        None,
        3 * MS,
    );
    assert!(
        matches!(changes.as_slice(), [(ChannelId(3), LeaseChange::Revoked(r)), (ChannelId(4), LeaseChange::Renewed)] if r.contains("preempted"))
    );
    assert_eq!(group.preempted_by(ChannelId(3)), Some(&safety));
    assert_eq!(group.preempted_by(ChannelId(4)), None, "still held");
    assert_eq!(group.preempted_by(ChannelId(5)), None, "not a part");
    assert!(!group.holds_all(3 * MS));
    assert!(group.lease(ChannelId(4), 3 * MS).is_some());
    assert_eq!(
        group.release(),
        vec![Command::ReleaseLease {
            channels: vec![ChannelId(4)],
            token: LeaseToken(9),
            to: None,
        }]
    );
}

fn ok_reply(leases: Vec<Lease>) -> CtlReply {
    CtlReply {
        request_id: 0,
        result: Ok(()),
        state: snapshot(5, 0, Mode::Active, leases.clone()),
        leases,
        keys: Vec::new(),
    }
}

fn change(snapshot: &AuthoritySnapshot) -> Option<LeaseChange> {
    let mut client = LeaseClient::new(me(), ChannelId(3), 0);
    granted(&mut client, None);
    client.on_snapshot(snapshot, None, 10 * MS)
}

#[test]
fn a_new_token_for_this_holder_revokes_the_old_lease_as_a_reissue() {
    let reissued = snapshot(6, 1, Mode::Active, vec![lease("web-1", 10, 1_000 * MS)]);
    assert_eq!(
        change(&reissued),
        Some(LeaseChange::Revoked(format!(
            "re-issued under {} (the binding changed)",
            LeaseToken(10)
        )))
    );
}

#[test]
fn the_same_token_under_another_holder_is_not_this_holders_lease() {
    let taken = snapshot(6, 1, Mode::Active, vec![lease("supervisor", 9, 1_000 * MS)]);
    assert!(
        matches!(change(&taken), Some(LeaseChange::Revoked(ref r)) if r.contains("preempted by supervisor"))
    );
}

#[test]
fn a_missing_lease_is_explained_by_the_mode() {
    for (mode, why) in [
        (Mode::Active, "ended by the host"),
        (Mode::Safe, "lapsed: the session is SAFE"),
        (Mode::Estop, "the session is in ESTOP"),
    ] {
        assert_eq!(
            change(&snapshot(6, 1, mode, Vec::new())),
            Some(LeaseChange::Revoked(why.into())),
            "{mode:?}"
        );
    }
}

#[test]
fn only_the_end_of_this_part_under_this_token_explains_the_loss() {
    let end = |ended: Lease| LeaseEnd {
        lease: ended,
        reason: Reason {
            code: ReasonCode::HeartbeatLapse,
            by: "web-1".into(),
            ..Reason::default()
        },
        by: None,
        to: None,
    };
    let mut gone = snapshot(6, 1, Mode::Active, Vec::new());
    gone.ended.push(end(Lease {
        channel: ChannelId(4),
        ..lease("web-1", 9, 1_000 * MS)
    }));
    gone.ended.push(end(lease("web-1", 8, 1_000 * MS)));
    assert_eq!(
        change(&gone),
        Some(LeaseChange::Revoked("ended by the host".into()))
    );
}

fn preempted_by(snapshot: &AuthoritySnapshot) -> Option<Lease> {
    let mut client = LeaseClient::new(me(), ChannelId(3), 0);
    granted(&mut client, None);
    assert!(matches!(
        client.on_snapshot(snapshot, None, 10 * MS),
        Some(LeaseChange::Revoked(_))
    ));
    client.preempted_by().cloned()
}

#[test]
fn only_a_higher_class_taking_the_part_is_a_preemption() {
    let supervisor = Lease {
        priority: PriorityClass::Safety,
        ..lease("supervisor", 10, 1_000 * MS)
    };
    let end = |code: ReasonCode, by: Option<Lease>| LeaseEnd {
        lease: lease("web-1", 9, 1_000 * MS),
        reason: Reason {
            code,
            by: "supervisor".into(),
            ..Reason::default()
        },
        by,
        to: None,
    };
    let mut taken = snapshot(6, 1, Mode::Active, vec![supervisor.clone()]);
    taken
        .ended
        .push(end(ReasonCode::Preempted, Some(supervisor.clone())));
    assert_eq!(preempted_by(&taken), Some(supervisor.clone()));
    let mut lapsed = snapshot(6, 1, Mode::Active, vec![supervisor.clone()]);
    lapsed.ended.push(end(ReasonCode::HeartbeatLapse, None));
    assert_eq!(preempted_by(&lapsed), None);
    let inferred = snapshot(6, 1, Mode::Active, vec![supervisor.clone()]);
    assert_eq!(preempted_by(&inferred), Some(supervisor));
    let same_class = snapshot(6, 1, Mode::Active, vec![lease("web-2", 10, 1_000 * MS)]);
    assert_eq!(preempted_by(&same_class), None);
    let mut client = LeaseClient::new(me(), ChannelId(3), 0);
    granted(&mut client, None);
    client.on_snapshot(&taken, None, 10 * MS);
    assert!(client.preempted_by().is_some());
    client.request(Fingerprint::from(7), None, 20 * MS);
    assert!(client.preempted_by().is_none());
}

#[test]
fn a_preemption_during_a_re_request_after_a_local_expiry_is_one() {
    let supervisor = Lease {
        priority: PriorityClass::Safety,
        ..lease("supervisor", 10, 2_000 * MS)
    };
    let mut taken = snapshot(6, 1, Mode::Active, vec![supervisor.clone()]);
    taken.ended.push(LeaseEnd {
        lease: lease("web-1", 9, 1_000 * MS),
        reason: Reason {
            code: ReasonCode::Preempted,
            by: "supervisor".into(),
            ..Reason::default()
        },
        by: Some(supervisor.clone()),
        to: None,
    });
    let refused = CtlReply {
        request_id: 0,
        result: Err(CtlError::new(CtlStatus::LeaseBusy, "held by supervisor")),
        state: taken.clone(),
        leases: Vec::new(),
        keys: Vec::new(),
    };
    let expired_and_asked_again = || {
        let mut client = LeaseClient::new(me(), ChannelId(3), 0);
        granted(&mut client, None);
        client.tick(300 * MS);
        assert!(client.lease().is_none(), "expired locally");
        client.request(Fingerprint::from(7), None, 300 * MS);
        client
    };
    let mut client = expired_and_asked_again();
    assert!(matches!(
        client.on_snapshot(&taken, None, 310 * MS),
        Some(LeaseChange::Revoked(_))
    ));
    assert_eq!(client.preempted_by(), Some(&supervisor));
    assert!(!client.on_reply(&refused, None, 320 * MS));
    assert_eq!(
        client.preempted_by(),
        Some(&supervisor),
        "the reply keeps it"
    );
    let mut client = expired_and_asked_again();
    assert!(!client.on_reply(&refused, None, 310 * MS));
    assert_eq!(client.preempted_by(), Some(&supervisor));
    let mut client = expired_and_asked_again();
    let still = snapshot(6, 1, Mode::Active, vec![lease("web-1", 9, 2_000 * MS)]);
    assert_eq!(client.on_snapshot(&still, None, 310 * MS), None);
    assert!(client.preempted_by().is_none());
}

#[test]
fn a_reply_grants_a_client_only_its_own_part_and_holder() {
    let other_part = Lease {
        channel: ChannelId(4),
        ..lease("web-1", 8, 1_000 * MS)
    };
    let other_holder = lease("supervisor", 7, 1_000 * MS);
    let mut client = LeaseClient::new(me(), ChannelId(3), 0);
    client.request(Fingerprint::from(7), None, 0);
    let reply = ok_reply(vec![
        other_part,
        other_holder,
        lease("web-1", 9, 1_000 * MS),
    ]);
    assert!(client.on_reply(&reply, None, MS));
    assert_eq!(client.token(), LeaseToken(9));
}

#[test]
fn a_group_reply_missing_a_part_is_not_all_held() {
    let parts = [ChannelId(3), ChannelId(4)];
    let reply = ok_reply(vec![lease("web-1", 9, 1_000 * MS)]);
    let mut group = LeaseGroup::new(&me(), &parts, 0);
    group.request(Fingerprint::from(7), None, 0);
    assert!(!group.on_reply(&reply, None, MS));
    assert_eq!(group.unheld(MS), vec![ChannelId(4)]);
    let mut some = LeaseGroup::new(&me(), &parts, 0);
    some.request_some(&parts, Fingerprint::from(7), None, 0);
    assert!(!some.on_reply_some(&parts, &reply, None, MS));
}

#[test]
fn a_group_releases_one_verb_per_token_with_all_its_parts() {
    let parts = [ChannelId(3), ChannelId(4), ChannelId(5)];
    let on = |channel, token| Lease {
        channel,
        ..lease("web-1", token, 1_000 * MS)
    };
    let mut group = LeaseGroup::new(&me(), &parts, 0);
    group.request(Fingerprint::from(7), None, 0);
    let reply = ok_reply(vec![
        on(ChannelId(3), 9),
        on(ChannelId(4), 9),
        on(ChannelId(5), 10),
    ]);
    assert!(group.on_reply(&reply, None, MS));
    assert_eq!(
        group.release(),
        vec![
            Command::ReleaseLease {
                channels: vec![ChannelId(3), ChannelId(4)],
                token: LeaseToken(9),
                to: None,
            },
            Command::ReleaseLease {
                channels: vec![ChannelId(5)],
                token: LeaseToken(10),
                to: None,
            }
        ]
    );
}

#[test]
fn a_group_reply_granting_every_part_asked_for_holds_them_all() {
    let mut group = LeaseGroup::new(&me(), &[ChannelId(3), ChannelId(4)], 0);
    group.request_some(&[ChannelId(3)], Fingerprint::from(7), None, 0);
    let reply = ok_reply(vec![lease("web-1", 9, 1_000 * MS)]);
    assert!(group.on_reply_some(&[ChannelId(3)], &reply, None, MS));
    assert_eq!(group.unheld(MS), vec![ChannelId(4)]);
}
