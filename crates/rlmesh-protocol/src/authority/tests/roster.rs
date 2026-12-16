use super::*;

#[test]
fn verbs_need_an_attached_participant() {
    let mut f = Fixture::new();
    assert_eq!(
        Fixture::status(f.run("stranger", Command::Arm, 0)),
        CtlStatus::NotAttached
    );
}

#[test]
fn a_device_attaches_only_with_the_roles_its_entry_allows() {
    let mut access = Access::default();
    access.set(
        "eye-1",
        DeviceAccess {
            roles: vec![Role::Embodiment, Role::Observer],
            ..DeviceAccess::new(Some(PriorityClass::Model))
        },
    );
    let status = |r: Result<(), CtlError>| r.err().map(|e| e.status);
    assert_eq!(
        status(access.check_attach("eye-1", &[Role::Embodiment], PriorityClass::Scripted)),
        None
    );
    assert_eq!(
        status(access.check_attach("eye-1", &[Role::Observer], PriorityClass::Scripted)),
        None
    );
    assert_eq!(
        status(access.check_attach("eye-1", &[Role::Controller], PriorityClass::Model)),
        Some(CtlStatus::NotAuthorized),
        "a stolen board never drives other robots"
    );
}

#[test]
fn an_attach_requiring_a_missing_feature_is_incompatible() {
    let mut f = Fixture::new();
    let future = |requires: Vec<String>| Command::Attach {
        name: "future".into(),
        roles: vec![Role::Controller],
        priority: PriorityClass::Model,
        protocol_minor: PROTOCOL_MINOR + 1,
        supports: vec!["merge.blend".into()],
        requires,
        workflow_edition: String::new(),
        estop: None,
    };
    assert_eq!(
        Fixture::status(f.run("future", future(vec!["merge.blend".into()]), 0)),
        CtlStatus::Incompatible
    );
    assert!(!f.auth.is_attached(&pid("future")));
    f.run("future", future(Vec::new()), 0)
        .expect("a newer minor with no requirement attaches");
    let snap = f.auth.snapshot(Vec::new(), 0);
    assert_eq!(
        snap.participant(&pid("future")).map(|p| p.supports.clone()),
        Some(vec!["merge.blend".to_string()])
    );
}

#[test]
fn heartbeats_renew_and_a_lapse_ends_only_that_holders_leases() {
    let mut f = Fixture::new();
    f.run("operator", Command::Arm, 0).expect("arm");
    let a = f.grant("controller", "cmd1", 0).expect("lease");
    f.grant("script", "cmd2", 0).expect("lease");
    let epoch = f.auth.epoch();
    let revision = f.auth.revision();
    for now in [50, 100, 150] {
        f.auth.heartbeat(&pid("controller"), epoch, now);
        f.auth.heartbeat(&pid("script"), epoch, now);
        assert!(f.auth.expire(now).is_empty());
    }
    assert_eq!(f.auth.revision(), revision, "renewals are not structural");
    f.auth.heartbeat(&pid("controller"), Epoch(1), 200);
    f.auth.heartbeat(&pid("script"), epoch, 200);
    let events = f.auth.expire(251);
    assert!(f.auth.revision() > revision, "a lapse is a newer state");
    assert_eq!((f.auth.mode(), f.auth.epoch()), (Mode::Active, epoch));
    assert!(events.iter().any(|e| matches!(
        e,
        AuthorityEvent::LeaseEnded { lease, reason, .. }
            if lease.token == a.token && reason.code == ReasonCode::HeartbeatLapse
    )));
    assert!(f.auth.lease(f.ch("cmd1")).is_none());
    assert!(f.auth.lease(f.ch("cmd2")).is_some());
    f.auth.heartbeat(&pid("controller"), epoch, 260);
    f.grant("controller", "cmd1", 260)
        .expect("no arm needed to lease again");
}

#[test]
fn a_lost_holder_stops_only_its_parts_of_one_robot() {
    let mut f = Fixture::new();
    f.run("operator", Command::Arm, 0).expect("arm");
    f.grant_with("controller", &["cmd1", "cmd3"], &[], 0)
        .expect("lease");
    f.grant("script", "cmd2", 0).expect("lease");
    let released = f.grant("operator", "cmd4", 0).expect("lease");
    f.release("operator", &released, 0).expect("release");
    let epoch = f.auth.epoch();
    assert!(f.auth.participant_lost(&pid("viewer"), 0).len() == 1);
    let events = f.auth.participant_lost(&pid("controller"), 1);
    assert_eq!((f.auth.mode(), f.auth.epoch()), (Mode::Active, epoch));
    let ended: Vec<ParticipantId> = f
        .auth
        .snapshot(Vec::new(), 1)
        .ended
        .into_iter()
        .map(|e| e.lease.holder)
        .collect();
    assert_eq!(
        ended,
        [pid("operator")],
        "a gone holder's endings go with it"
    );
    assert!(f.auth.lease(f.ch("cmd1")).is_none());
    assert!(f.auth.lease(f.ch("cmd2")).is_some());
    assert!(f.auth.held(&pid("robot")).is_none());
    assert!(!f.auth.is_attached(&pid("controller")));
    assert!(
        f.auth.binding(&pid("controller")).is_none(),
        "gone with it: its presence grace was its time to come back"
    );
    let told = events
        .iter()
        .find(|e| matches!(e, AuthorityEvent::HolderLost { .. }))
        .expect("the loss is reported");
    assert_eq!(
        told.to_string(),
        "holder controller lost (HOLDER_LOST): released robot:cmd1, robot:cmd3"
    );
    f.auth.participant_lost(&pid("script"), 2);
    assert_eq!((f.auth.mode(), f.auth.epoch()), (Mode::Armed, epoch));
    assert_eq!(f.auth.mode_reason().code, ReasonCode::LastRelease);
}

#[test]
fn a_lost_or_lapsed_holder_on_one_robot_leaves_another_robot_driving() {
    type End = fn(&mut Fixture, Epoch);
    let rows: [(&str, End); 2] = [
        ("lost", |f, _| {
            f.auth.participant_lost(&pid("controller"), 1);
        }),
        ("lapsed", |f, epoch| {
            for now in [50, 100, 150] {
                f.auth.heartbeat(&pid("controller"), epoch, now);
                f.auth.heartbeat(&pid("script"), epoch, now);
                assert!(f.auth.expire(now).is_empty());
            }
            f.auth.heartbeat(&pid("script"), epoch, 200);
            let ended = f.auth.expire(251);
            assert!(ended.iter().any(|e| matches!(
                e,
                AuthorityEvent::LeaseEnded { reason, .. }
                    if reason.code == ReasonCode::HeartbeatLapse
            )));
        }),
    ];
    for (row, end) in rows {
        let mut f = Fixture::new();
        f.run(
            "other",
            attach("other", vec![Role::Embodiment], PriorityClass::Scripted),
            0,
        )
        .expect("attach");
        let map = r#"{"wheel": {"kind": "joints", "hz": 500, "count": 6, "fields": ["pos"],
                      "command": "position", "safe": "stop"}}"#;
        f.run("other", declare(map), 0).expect("declare");
        f.bind("controller", 11, &["cmd1"]).expect("bind");
        f.bind("script", 12, &["wheel"]).expect("bind");
        f.run("operator", Command::Arm, 0).expect("arm");
        f.grant("controller", "cmd1", 0).expect("lease");
        f.grant("script", "wheel", 0).expect("lease");
        let epoch = f.auth.epoch();
        end(&mut f, epoch);
        assert_eq!(
            (f.auth.mode(), f.auth.epoch()),
            (Mode::Active, epoch),
            "{row}"
        );
        assert!(f.auth.lease(f.ch("cmd1")).is_none(), "{row}");
        assert!(f.auth.lease(f.ch("wheel")).is_some(), "{row}");
        assert!(f.auth.held(&pid("robot")).is_none(), "{row}");
        assert!(f.auth.held(&pid("other")).is_none(), "{row}");
    }
}

#[test]
fn a_replaced_holder_ends_only_its_leases() {
    let mut f = Fixture::new();
    f.run("operator", Command::Arm, 0).expect("arm");
    f.grant("controller", "cmd1", 0).expect("lease");
    f.grant("script", "cmd2", 0).expect("lease");
    let epoch = f.auth.epoch();
    let restarted = Identity {
        device: crate::auth::LOCAL_DEVICE.into(),
        generation: 1,
    };
    let applied = f
        .auth
        .apply_from(
            Request {
                from: pid("controller"),
                epoch: None,
                request_id: 0,
                command: attach("controller", vec![Role::Controller], PriorityClass::Model),
            },
            &restarted,
            1,
        )
        .expect("re-attach");
    assert_eq!((f.auth.mode(), f.auth.epoch()), (Mode::Active, epoch));
    assert!(f.auth.lease(f.ch("cmd1")).is_none());
    assert!(f.auth.lease(f.ch("cmd2")).is_some());
    assert!(applied.events.iter().any(|e| matches!(
        e,
        AuthorityEvent::HolderLost { holder, code: ReasonCode::HolderDetached, parts }
            if holder == &pid("controller") && parts == &["robot:cmd1"]
    )));
}

#[test]
fn presence_is_heartbeats_and_a_lost_robot_stays_in_the_roster() {
    let mut f = Fixture::new();
    f.run("operator", Command::Arm, 0).expect("arm");
    let lease = f.grant("controller", "cmd1", 0).expect("lease");
    let epoch = f.auth.epoch();
    let beat = |f: &mut Fixture, ids: &[&str], now| {
        for id in ids {
            f.auth.heartbeat(&pid(id), epoch, now);
        }
    };
    let everyone = ["robot", "controller", "operator", "script", "viewer"];
    f.auth.presence_hint(&pid("robot"), 10);
    beat(&mut f, &everyone, 50);
    assert!(f.auth.expire(140).is_empty());
    beat(&mut f, &everyone, 140);
    f.auth.presence_hint(&pid("robot"), 150);
    beat(&mut f, &everyone[1..], 200);
    f.auth.expire(251);
    assert_eq!(f.auth.mode(), Mode::Armed);
    assert_eq!(
        f.auth.held(&pid("robot")).map(|r| (r.code, r.by.as_str())),
        Some((ReasonCode::RobotLost, "robot"))
    );
    let view = f.auth.snapshot(Vec::new(), 251);
    let robot = view.participant(&pid("robot")).expect("kept");
    assert!(!robot.present);
    assert_eq!(
        robot.left.as_ref().map(|r| r.code),
        Some(ReasonCode::RobotLost)
    );
    assert!(view.part(f.ch("cmd1")).is_some(), "its parts remain");
    assert!(
        view.ended
            .iter()
            .any(|e| { e.lease.token == lease.token && e.reason.code == ReasonCode::RobotLost })
    );
    assert_eq!(
        Fixture::status(f.run("robot", Command::Clear, 252)),
        CtlStatus::NotAttached
    );
    let back = attach("robot", vec![Role::Embodiment], PriorityClass::Scripted);
    f.run("robot", back, 260).expect("re-attach");
    assert!(f.auth.is_attached(&pid("robot")));
    f.auth.expire(260 + 1_000_000_001);
    let view = f.auth.snapshot(Vec::new(), 0);
    assert!(view.participant(&pid("viewer")).is_none());
    assert!(view.participant(&pid("robot")).is_some_and(|r| !r.present));
}

#[test]
fn revoking_a_device_detaches_its_participants_and_no_one_elses() {
    let mut f = Fixture::new();
    f.auth
        .config
        .access
        .set("laptop", DeviceAccess::new(Some(PriorityClass::Model)));
    f.run_as(
        "laptop",
        "web",
        1,
        attach("web", vec![Role::Controller], PriorityClass::Model),
        0,
    )
    .expect("attach");
    let (events, detached) = f.auth.revoke("laptop", 1);
    assert_eq!(detached, [pid("web")]);
    assert!(events.iter().any(|e| matches!(
        e,
        AuthorityEvent::Detached { participant, reason: DetachReason::Revoked }
            if participant == &pid("web")
    )));
    assert!(!f.auth.is_attached(&pid("web")));
    for id in ["robot", "controller", "operator", "script", "viewer"] {
        assert!(f.auth.is_attached(&pid(id)), "{id}");
    }
    let again = attach("web", vec![Role::Controller], PriorityClass::Model);
    assert_eq!(
        Fixture::status(f.run_as("laptop", "web", 2, again, 2)),
        CtlStatus::NotAuthorized
    );
}
