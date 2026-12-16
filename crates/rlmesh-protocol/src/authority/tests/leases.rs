use super::*;

#[test]
fn first_lease_activates_and_releasing_the_last_rearms() {
    let mut f = Fixture::new();
    assert_eq!(
        Fixture::status(f.grant("controller", "cmd4", 0)),
        CtlStatus::InvalidTransition,
        "grant before arm"
    );
    f.run("operator", Command::Arm, 0).expect("arm");
    assert_eq!(
        Fixture::status(f.grant("viewer", "cmd4", 0)),
        CtlStatus::Forbidden
    );
    let lease = f.grant("controller", "cmd4", 10).expect("grant");
    assert_eq!(f.auth.mode(), Mode::Active);
    assert_eq!(lease.expires_ns, 10 + GRACE as i64);
    assert_eq!(lease.binding, f.fingerprint("controller"));
    f.auth
        .check_fence(f.ch("cmd4"), lease.token, f.auth.epoch(), 20)
        .expect("fence");

    let revision = f.auth.revision();
    let renewed = f.grant("controller", "cmd4", 50).expect("re-grant");
    assert_eq!(renewed.token, lease.token, "renewal keeps the token");
    assert_eq!(f.auth.revision(), revision, "renewal is not structural");

    f.release("controller", &lease, 60).expect("release");
    assert_eq!(f.auth.mode(), Mode::Armed);
    assert!(f.auth.lease(f.ch("cmd4")).is_none());
}

#[test]
fn a_multi_part_grant_is_all_or_none() {
    let mut f = Fixture::new();
    f.run("operator", Command::Arm, 0).expect("arm");
    let script = f.grant("script", "cmd3", 0).expect("script lease");
    f.grant("operator", "cmd2", 0).expect("operator lease");
    assert_eq!(
        Fixture::status(f.grant_with("controller", &["cmd1", "cmd3", "cmd2"], &[], 1)),
        CtlStatus::LeaseBusy
    );
    assert!(f.auth.lease(f.ch("cmd1")).is_none());
    assert_eq!(
        f.auth.lease(f.ch("cmd3")).map(|l| l.token),
        Some(script.token)
    );

    let leases = f
        .grant_with("controller", &["cmd1", "cmd3"], &[], 2)
        .expect("all of it");
    assert_eq!(leases.len(), 2);
    assert_eq!(leases[0].token, leases[1].token, "one token per request");
    assert!(leases[0].token > script.token);

    let cmd1 = f.ch("cmd1");
    for (paths, release) in [
        (vec!["cmd4", "cmd4"], vec![]),
        (vec!["cmd4"], vec!["cmd4"]),
        (vec!["cmd4"], vec!["cmd2"]),
        (vec!["ft"], vec![]),
        (vec![], vec![]),
    ] {
        assert_eq!(
            Fixture::status(f.grant_with("controller", &paths, &release, 3)),
            CtlStatus::InvalidRequest,
            "{paths:?} releasing {release:?}"
        );
    }
    assert_eq!(
        f.auth.lease(cmd1).map(|l| l.holder.clone()),
        Some(pid("controller"))
    );
}

#[test]
fn a_lease_needs_the_requesters_current_binding() {
    let mut f = Fixture::new();
    f.run("operator", Command::Arm, 0).expect("arm");
    f.bind("script", 30, &["cmd1"]).expect("narrow binding");
    assert_eq!(
        Fixture::status(f.grant("script", "cmd2", 0)),
        CtlStatus::NotBound,
        "outside the binding"
    );
    let stale = Command::GrantLease {
        channels: vec![f.ch("cmd1")],
        release: Vec::new(),
        binding: Fingerprint::from(3),
        ttl_ns: None,
    };
    assert_eq!(
        Fixture::status(f.run("script", stale, 0)),
        CtlStatus::NotBound,
        "a binding that is not current"
    );
    f.run(
        "robot",
        attach("x", vec![Role::Controller], PriorityClass::Model),
        0,
    )
    .expect("re-attach as a controller");
    let unbound = Command::GrantLease {
        channels: vec![f.ch("cmd1")],
        release: Vec::new(),
        binding: Fingerprint::from(1),
        ttl_ns: None,
    };
    assert_eq!(
        Fixture::status(f.run("robot", unbound, 0)),
        CtlStatus::NotBound
    );
    assert_eq!(
        Fixture::status(f.bind("script", 31, &["ft"])),
        CtlStatus::UnknownPath
    );
    assert_eq!(
        Fixture::status(f.bind("script", 31, &["cmd1", "cmd1"])),
        CtlStatus::InvalidRequest
    );
    assert_eq!(
        Fixture::status(f.bind("script", 30, &["cmd2"])),
        CtlStatus::InvalidRequest,
        "one fingerprint, one binding"
    );
    assert_eq!(
        Fixture::status(f.bind("viewer", 40, &[])),
        CtlStatus::Forbidden
    );
}

#[test]
fn rebinding_reissues_the_holders_leases_under_a_fresh_token() {
    let mut f = Fixture::new();
    f.run("operator", Command::Arm, 0).expect("arm");
    let old = f
        .grant_with("controller", &["cmd1", "cmd2"], &[], 0)
        .expect("leases");
    let epoch = f.auth.epoch();
    let applied = f
        .bind(
            "controller",
            1,
            &["cmd1", "cmd2", "cmd3", "cmd4", "arm", "arm/tcp"],
        )
        .expect("same binding");
    assert!(applied.events.is_empty());
    let applied = f.bind("controller", 11, &["cmd1"]).expect("rebind");
    let rebound = f.auth.lease(f.ch("cmd1")).expect("kept").clone();
    assert!(rebound.token > old[0].token, "a fresh token");
    assert_eq!(rebound.binding, Fingerprint::from(11));
    assert!(
        f.auth.lease(f.ch("cmd2")).is_none(),
        "outside the new binding"
    );
    assert!(applied.events.iter().any(|e| matches!(
        e,
        AuthorityEvent::LeaseRebound { previous, .. } if previous.token == old[0].token
    )));
    assert!(matches!(
        f.auth.check_fence(f.ch("cmd1"), old[0].token, epoch, 1),
        Err(FenceError::StaleToken { .. })
    ));
    assert_eq!(f.auth.mode(), Mode::Active);
    f.bind("controller", 12, &["cmd4"]).expect("rebind");
    assert_eq!(f.auth.mode(), Mode::Armed);
}

#[test]
fn a_new_fingerprint_replaces_the_table_and_the_same_one_must_name_the_same_binding() {
    use crate::wire::{ActionGrid, ContractMode, StreamContract};
    let mut f = Fixture::new();
    let (cmd1, ft) = (f.ch("cmd1"), f.ch("ft"));
    let latest = StreamContract {
        channel: ft,
        mode: ContractMode::Latest,
        delivery_hz: 20.0,
        history: 1,
        max_age: Some(core::time::Duration::from_millis(150)),
        max_age_explicit: false,
    };
    let declare = |fp: u64, revision: u32, table: &str, replan_hz, delivery_hz, dt_ms| {
        Command::DeclareBinding {
            fingerprint: Fingerprint::from(fp),
            revision,
            table_json: table.into(),
            channels: vec![cmd1],
            replan_hz,
            contracts: vec![StreamContract {
                delivery_hz,
                ..latest.clone()
            }],
            grids: vec![ActionGrid {
                channel: cmd1,
                dt: core::time::Duration::from_millis(dt_ms),
                chunk: 0,
            }],
        }
    };
    let bound = |f: &Fixture| {
        f.auth
            .snapshot(Vec::new(), 0)
            .binding(&pid("controller"))
            .cloned()
            .expect("bound")
    };
    f.run(
        "controller",
        declare(21, 1, r#"{"rev": 1}"#, 20.0, 20.0, 10),
        0,
    )
    .expect("declare");
    f.run(
        "controller",
        declare(22, 2, r#"{"rev": 2}"#, 20.0, 20.0, 10),
        0,
    )
    .expect("a new fingerprint");
    let declared = bound(&f);
    assert_eq!(
        (declared.fingerprint, declared.table_json.as_str()),
        (Fingerprint::from(22), r#"{"rev": 2}"#)
    );
    let applied = f
        .run(
            "controller",
            declare(22, 3, r#"{"rev": 2}"#, 20.0, 20.0, 10),
            0,
        )
        .expect("the same binding");
    assert!(applied.events.is_empty());
    assert_eq!(bound(&f), declared);
    for (command, what) in [
        (declare(22, 4, r#"{"rev": 3}"#, 20.0, 20.0, 10), "table"),
        (
            declare(22, 4, r#"{"rev": 2}"#, 30.0, 20.0, 10),
            "replan rate",
        ),
        (
            declare(22, 4, r#"{"rev": 2}"#, 20.0, 30.0, 10),
            "set of delivery contracts",
        ),
        (
            declare(22, 4, r#"{"rev": 2}"#, 20.0, 20.0, 20),
            "set of action grids",
        ),
    ] {
        let err = f.run("controller", command, 0).expect_err(what);
        assert_eq!(err.status, CtlStatus::InvalidRequest, "{err}");
        assert_eq!(
            err.message,
            format!(
                "fingerprint {} already names a binding with another {what}",
                Fingerprint::from(22)
            )
        );
        assert_eq!(bound(&f), declared);
    }
}

#[test]
fn command_groups_hold_one_member_and_switch_atomically() {
    let mut f = Fixture::new();
    f.run("operator", Command::Arm, 0).expect("arm");
    assert_eq!(
        Fixture::status(f.grant_with("controller", &["arm", "arm/tcp"], &[], 0)),
        CtlStatus::InvalidRequest,
        "two members of one group in one request"
    );
    let joint = f.grant("controller", "arm", 0).expect("arm");
    assert_eq!(
        Fixture::status(f.grant("controller", "arm/tcp", 1)),
        CtlStatus::GroupBusy,
        "holding a member without releasing it"
    );
    assert_eq!(
        Fixture::status(f.grant("script", "arm/tcp", 1)),
        CtlStatus::GroupBusy,
        "a member held by a higher class"
    );
    let applied = f
        .run(
            "controller",
            Command::GrantLease {
                channels: vec![f.ch("arm/tcp")],
                release: vec![f.ch("arm")],
                binding: f.fingerprint("controller"),
                ttl_ns: None,
            },
            2,
        )
        .expect("switch");
    let tcp = applied.leases[0].clone();
    assert!(tcp.token > joint.token);
    assert!(f.auth.lease(f.ch("arm")).is_none());
    let revision = f.auth.revision();

    let human = f
        .grant("operator", "arm", 3)
        .expect("preempt across the group");
    assert_eq!(f.auth.revision(), revision + 1);
    assert!(f.auth.lease(f.ch("arm/tcp")).is_none());
    assert_eq!(
        f.auth.lease(f.ch("arm")).map(|l| l.token),
        Some(human.token)
    );
    assert_eq!(
        Fixture::status(f.grant("controller", "arm/tcp", 4)),
        CtlStatus::GroupBusy
    );
    f.grant("controller", "cmd1", 4).expect("ungrouped");
}

#[test]
fn a_grant_from_a_stale_epoch_is_refused() {
    let mut f = Fixture::new();
    f.run("operator", Command::Arm, 0).expect("arm");
    let result = f.auth.apply(
        Request {
            from: pid("controller"),
            epoch: Some(Epoch(1)),
            request_id: 0,
            command: Command::GrantLease {
                channels: vec![f.ch("cmd1")],
                release: Vec::new(),
                binding: f.fingerprint("controller"),
                ttl_ns: None,
            },
        },
        0,
    );
    assert_eq!(Fixture::status(result), CtlStatus::StaleEpoch);
}

#[test]
fn operator_preempts_model_and_the_old_token_is_fenced() {
    let mut f = Fixture::new();
    f.run("operator", Command::Arm, 0).expect("arm");
    let model = f.grant("controller", "cmd1", 0).expect("model lease");
    let human = f.grant("operator", "cmd1", 5).expect("preempt");
    assert!(human.token > model.token, "preemption bumps the token");
    assert_eq!(f.auth.mode(), Mode::Active);

    let epoch = f.auth.epoch();
    let cmd1 = f.ch("cmd1");
    assert_eq!(
        f.auth.check_fence(cmd1, model.token, epoch, 6),
        Err(FenceError::StaleToken {
            channel: cmd1,
            current: human.token,
            got: model.token
        })
    );
    f.auth
        .check_fence(cmd1, human.token, epoch, 6)
        .expect("new token");
    assert_eq!(
        Fixture::status(f.release("controller", &model, 7)),
        CtlStatus::StaleToken
    );
    assert_eq!(
        Fixture::status(f.grant("controller", "cmd1", 8)),
        CtlStatus::LeaseBusy
    );
    f.release("operator", &human, 9).expect("release");
    let again = f.grant("controller", "cmd1", 10).expect("model again");
    assert!(again.token > human.token);
    let ended = f.auth.snapshot(Vec::new(), 10).ended;
    let why: Vec<_> = ended
        .iter()
        .map(|e| (e.lease.token, e.reason.code, e.by.as_ref().map(|b| b.token)))
        .collect();
    assert_eq!(
        why,
        [
            (model.token, ReasonCode::Preempted, Some(human.token)),
            (human.token, ReasonCode::Released, None),
        ]
    );
    assert_eq!(f.auth.mode_reason().code, ReasonCode::FirstLease);
}

#[test]
fn equal_or_lower_classes_cannot_preempt() {
    let mut f = Fixture::new();
    f.run("operator", Command::Arm, 0).expect("arm");
    f.grant("controller", "cmd1", 0).expect("lease");
    assert_eq!(
        Fixture::status(f.grant("script", "cmd1", 1)),
        CtlStatus::LeaseBusy
    );
    f.grant("script", "cmd2", 1).expect("other part");
}

#[test]
fn the_snapshot_fence_matches_the_host() {
    let mut f = Fixture::new();
    f.run("operator", Command::Arm, 0).expect("arm");
    let lease = f.grant("controller", "cmd3", 0).expect("lease");
    let snap = f.auth.snapshot(Vec::new(), 1);
    snap.check_fence(f.ch("cmd3"), lease.token, snap.epoch)
        .expect("fence");
    assert_eq!(snap.protocol_minor, PROTOCOL_MINOR);
    assert_eq!(snap.clock_mode, ClockMode::Wall);
    assert_eq!(
        snap.part_at(&pid("robot"), "cmd3").map(|p| p.channel),
        Some(f.ch("cmd3"))
    );
    assert_eq!(snap.group_members(&pid("robot"), "arm").count(), 2);
    let applied = snap
        .part(f.ch("cmd3"))
        .and_then(|p| p.applied_channel)
        .expect("applied");
    assert_eq!(
        snap.stream(applied).map(|s| (s.applied, s.path)),
        Some((true, "cmd3/_applied".to_string()))
    );
    assert!(snap.binding(&pid("controller")).is_some());
    let later = f.auth.snapshot(Vec::new(), 2);
    assert!(later.is_newer_than(&snap));
    assert!(!snap.is_newer_than(&snap) && !snap.is_newer_than(&later));
}

#[test]
fn refusals_and_events_name_the_part_as_robot_and_path() {
    let mut f = Fixture::new();
    f.run("operator", Command::Arm, 0).expect("arm");
    let lease = f.grant("operator", "cmd2", 0).expect("operator lease");
    let busy = f.grant("controller", "cmd2", 1).expect_err("held higher");
    assert_eq!(
        busy.message,
        "robot:cmd2 is held by operator at Operator; controller at Model cannot preempt it"
    );
    f.grant("operator", "arm", 2).expect("group lease");
    let group = f.grant("controller", "arm/tcp", 3).expect_err("group held");
    assert_eq!(
        group.message,
        "robot:arm, in the command group of robot:arm/tcp, is held by operator at Operator"
    );
    let release = f.release("script", &lease, 4).expect_err("not the holder");
    assert!(
        release
            .message
            .starts_with("robot:cmd2 is held by operator"),
        "{}",
        release.message
    );
    let granted = f
        .run(
            "controller",
            Command::GrantLease {
                channels: vec![f.ch("cmd1")],
                release: Vec::new(),
                binding: f.fingerprint("controller"),
                ttl_ns: None,
            },
            5,
        )
        .expect("free part");
    let line = granted.events[0].to_string();
    assert!(
        line.starts_with("lease robot:cmd1 granted to controller"),
        "{line}"
    );
}

#[test]
fn the_host_fence_holds_through_the_expiry_instant_and_no_later() {
    let mut f = Fixture::new();
    f.run("operator", Command::Arm, 0).expect("arm");
    let lease = f.grant("controller", "cmd4", 10).expect("grant");
    let (channel, epoch) = (lease.channel, f.auth.epoch());
    f.auth
        .check_fence(channel, lease.token, epoch, lease.expires_ns)
        .expect("at the instant");
    assert!(matches!(
        f.auth
            .check_fence(channel, lease.token, epoch, lease.expires_ns + 1),
        Err(FenceError::Expired { .. })
    ));
}

#[test]
fn lease_count_counts_the_leases_held() {
    let mut f = Fixture::new();
    f.run("operator", Command::Arm, 0).expect("arm");
    assert_eq!(f.auth.lease_count(), 0);
    f.grant("controller", "cmd1", 0).expect("grant");
    f.grant("controller", "cmd2", 0).expect("grant");
    assert_eq!(f.auth.lease_count(), 2);
}

#[test]
fn an_authority_reports_the_session_it_was_made_for() {
    let session = SessionId::named("demo");
    let auth = Authority::new(session, AuthorityConfig::default());
    assert_eq!(auth.session(), session);
}

#[test]
fn a_lease_of_the_same_class_is_not_preempted() {
    let mut f = Fixture::new();
    f.auth
        .apply(
            Request {
                from: pid("rival"),
                epoch: None,
                request_id: 0,
                command: attach("rival", vec![Role::Controller], PriorityClass::Model),
            },
            0,
        )
        .expect("attach");
    f.bind("rival", 9, &["cmd1"]).expect("bind");
    f.run("operator", Command::Arm, 0).expect("arm");
    f.grant("controller", "cmd1", 0).expect("grant");
    assert_eq!(
        Fixture::status(f.grant("rival", "cmd1", 0)),
        CtlStatus::LeaseBusy
    );
}

#[test]
fn a_holder_asking_for_a_peer_of_its_own_part_is_told_to_release_it() {
    let mut f = Fixture::new();
    f.run("operator", Command::Arm, 0).expect("arm");
    f.grant("controller", "arm", 0).expect("grant");
    let err = f.grant("controller", "arm/tcp", 0).expect_err("refused");
    assert_eq!(err.status, CtlStatus::GroupBusy);
    assert!(
        err.message.contains("release it in the same request"),
        "{}",
        err.message
    );
}

#[test]
fn a_peer_held_at_the_same_class_is_not_preempted() {
    let mut f = Fixture::new();
    f.auth
        .apply(
            Request {
                from: pid("rival"),
                epoch: None,
                request_id: 0,
                command: attach("rival", vec![Role::Controller], PriorityClass::Model),
            },
            0,
        )
        .expect("attach");
    f.bind("rival", 9, &["arm/tcp"]).expect("bind");
    f.run("operator", Command::Arm, 0).expect("arm");
    let tcp = f.grant("rival", "arm/tcp", 0).expect("grant");
    assert_eq!(
        Fixture::status(f.grant("controller", "arm", 0)),
        CtlStatus::GroupBusy
    );
    assert_eq!(f.auth.lease(tcp.channel), Some(&tcp));
}

#[test]
fn a_zero_ttl_takes_the_grace_and_any_other_is_taken_as_asked() {
    let mut f = Fixture::new();
    f.run("operator", Command::Arm, 0).expect("arm");
    let mut grant = |path: &str, ttl_ns| {
        let command = Command::GrantLease {
            channels: vec![f.ch(path)],
            release: Vec::new(),
            binding: f.fingerprint("controller"),
            ttl_ns: Some(ttl_ns),
        };
        f.run("controller", command, 10).expect("grant").leases[0].expires_ns
    };
    assert_eq!(grant("cmd1", 0), 10 + GRACE as i64);
    assert_eq!(grant("cmd2", 5), 15);
}

#[test]
fn an_estop_ends_every_lease_as_voided_by_it() {
    let mut f = Fixture::new();
    f.run("operator", Command::Arm, 0).expect("arm");
    f.grant("controller", "cmd1", 0).expect("grant");
    let estop = Command::Estop {
        reason: "button".into(),
        code: ReasonCode::Unspecified,
        origin: None,
        at_ns: 0,
    };
    f.run("viewer", estop, 1).expect("estop");
    let ended = f.auth.snapshot(Vec::new(), 1).ended;
    assert_eq!(
        ended.last().map(|e| e.reason.code),
        Some(ReasonCode::VoidedByEstop)
    );
}

#[test]
fn a_reserved_token_is_newer_than_any_issued_and_never_issued_again() {
    let mut f = Fixture::new();
    f.run("operator", Command::Arm, 0).expect("arm");
    let first = f.grant("controller", "cmd1", 0).expect("grant");
    let reserved = f.auth.reserve_token();
    assert!(reserved > first.token);
    let request = Request {
        from: pid("script"),
        epoch: Some(f.auth.epoch()),
        request_id: 0,
        command: Command::GrantLease {
            channels: vec![f.ch("cmd2")],
            release: Vec::new(),
            binding: f.fingerprint("script"),
            ttl_ns: None,
        },
    };
    let local = Identity {
        device: crate::auth::LOCAL_DEVICE.into(),
        generation: 0,
    };
    let minted = f
        .auth
        .apply_minting(request, &local, 1, reserved)
        .expect("grant");
    assert_eq!(minted.leases[0].token, reserved);
    let unused = f.auth.reserve_token();
    let next = f.grant("operator", "cmd3", 2).expect("grant");
    assert!(next.token > unused && unused > reserved);
}
