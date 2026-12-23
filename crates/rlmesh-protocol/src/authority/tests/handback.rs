use super::*;
use crate::wire::version::LEASE_HANDBACK;

fn armed() -> Fixture {
    let mut f = Fixture::new();
    let mut command = attach("model", vec![Role::Controller], PriorityClass::Model);
    if let Command::Attach { supports, .. } = &mut command {
        supports.push(LEASE_HANDBACK.into());
    }
    f.run("model", command, 0).expect("attach");
    f.bind(
        "model",
        9,
        &["cmd1", "cmd2", "cmd3", "cmd4", "arm", "arm/tcp"],
    )
    .expect("bind");
    f.run("operator", Command::Arm, 0).expect("arm");
    f
}

fn hand_back(f: &mut Fixture, lease: &Lease, to: &str) -> Result<Applied, CtlError> {
    f.run(
        "operator",
        Command::ReleaseLease {
            channels: vec![lease.channel],
            token: lease.token,
            to: Some(pid(to)),
        },
        20,
    )
}

fn refusal(result: Result<Applied, CtlError>) -> (CtlStatus, String) {
    let err = result.expect_err("refused");
    (err.status, err.message)
}

#[test]
fn a_release_hands_a_part_back_only_to_the_controller_its_lease_took_it_from() {
    let mut f = armed();
    f.grant("model", "arm", 1).expect("model");
    let tcp = f
        .grant("operator", "arm/tcp", 2)
        .expect("operator preempts");
    assert_eq!(
        refusal(hand_back(&mut f, &tcp, "script")),
        (
            CtlStatus::InvalidRequest,
            "cannot hand robot:arm/tcp back to script: this lease took it from model, and only \
             that controller is parked on it"
                .into()
        )
    );
    assert_eq!(
        f.auth.lease(f.ch("arm/tcp")),
        Some(&tcp),
        "a refusal changes nothing"
    );
    hand_back(&mut f, &tcp, "model").expect("handed back");
    assert!(f.auth.lease(f.ch("arm/tcp")).is_none(), "released");
    let end = f.auth.snapshot(Vec::new(), 20).ended.pop().expect("end");
    assert_eq!(
        (end.lease.token, end.reason.code, end.to),
        (tcp.token, ReasonCode::Released, Some(pid("model")))
    );
    assert_eq!(end.reason.detail, "handed back to model");

    f.grant("model", "cmd1", 3).expect("model");
    let cmd1 = f.grant("operator", "cmd1", 4).expect("operator preempts");
    f.release("operator", &cmd1, 5).expect("release");
    let end = f.auth.snapshot(Vec::new(), 5).ended.pop().expect("end");
    assert_eq!((end.lease.token, end.to), (cmd1.token, None));
    assert_eq!(
        refusal(hand_back(&mut f, &cmd1, "model")).0,
        CtlStatus::StaleToken
    );
}

#[test]
fn a_hand_back_is_refused_with_nothing_parked_an_old_peer_or_the_robot_held() {
    let mut f = armed();
    let free = f.grant("operator", "cmd2", 1).expect("free part");
    assert_eq!(
        refusal(hand_back(&mut f, &free, "model")),
        (
            CtlStatus::InvalidRequest,
            "cannot hand robot:cmd2 back to model: this lease took it from nobody, so no \
             controller is parked on it to hand back to"
                .into()
        )
    );
    f.grant("controller", "cmd3", 2).expect("old peer");
    let cmd3 = f.grant("operator", "cmd3", 3).expect("operator preempts");
    assert_eq!(
        refusal(hand_back(&mut f, &cmd3, "controller")),
        (
            CtlStatus::Incompatible,
            "cannot hand robot:cmd3 back to controller: it does not support lease.handback and \
             would stay parked; release plainly and call resume() in its process"
                .into()
        )
    );
    f.grant("model", "cmd1", 4).expect("model");
    let cmd1 = f.grant("operator", "cmd1", 5).expect("operator preempts");
    f.run(
        "robot",
        declare(&robot_map(
            r#", "cmd5": {"kind": "joints", "hz": 500, "count": 6, "fields": ["pos"],
                 "command": "position", "safe": "stop"}"#,
        )),
        6,
    )
    .expect("declare more");
    assert_eq!(
        f.auth.lease(f.ch("cmd1")),
        Some(&cmd1),
        "still held by the operator"
    );
    let (status, message) = refusal(hand_back(&mut f, &cmd1, "model"));
    assert_eq!(status, CtlStatus::NotReady);
    assert!(
        message.starts_with("cannot hand robot:cmd1 back to model: robot stopped on its own")
            && message.ends_with("; a hand-back never clears that"),
        "{message}"
    );
    f.release("operator", &cmd1, 7)
        .expect("a plain release still goes");
    assert!(
        f.auth
            .snapshot(Vec::new(), 7)
            .held
            .iter()
            .any(|h| h.robot == pid("robot")),
        "the hold stays"
    );
}

#[test]
fn a_lease_that_only_ran_out_still_goes_back_to_whom_it_was_taken_from() {
    enum Then {
        Again,
        Disarmed,
        Another,
    }
    for then in [Then::Again, Then::Disarmed, Then::Another] {
        let mut f = armed();
        f.grant("model", "cmd1", 1).expect("model");
        let lease = f.grant("operator", "cmd1", 2).expect("operator preempts");
        f.auth.expire(lease.expires_ns + 1);
        assert!(f.auth.lease(f.ch("cmd1")).is_none(), "ran out");
        let now = lease.expires_ns + 2;
        match then {
            Then::Again => {}
            Then::Disarmed => {
                f.run("operator", Command::Disarm, now).expect("disarm");
                f.run("operator", Command::Arm, now).expect("arm");
            }
            Then::Another => {
                let other = f.grant("script", "cmd1", now).expect("a free part");
                f.release("script", &other, now).expect("release");
            }
        }
        let again = f.grant("operator", "cmd1", now).expect("free again");
        let handed = hand_back(&mut f, &again, "model");
        assert_eq!(handed.is_ok(), matches!(then, Then::Again), "{handed:?}");
    }
}

#[test]
fn a_hand_back_is_still_told_once_the_giver_has_left() {
    let mut f = armed();
    f.grant("model", "cmd1", 1).expect("model");
    let cmd1 = f.grant("operator", "cmd1", 2).expect("operator preempts");
    hand_back(&mut f, &cmd1, "model").expect("handed back");
    f.run("operator", Command::Detach, 21).expect("detach");
    let ended = |f: &Fixture| f.auth.snapshot(Vec::new(), 22).ended;
    let told = |f: &Fixture| ended(f).iter().any(|e| e.to == Some(pid("model")));
    assert!(told(&f));
    f.run("controller", Command::Disarm, 21).expect("disarm");
    f.run("controller", Command::Arm, 21).expect("arm");
    let other = f.grant("script", "cmd1", 22).expect("a free part");
    assert!(
        told(&f),
        "whatever happens to the part before the model looks"
    );
    f.release("script", &other, 22).expect("release");
    for _ in 0..40 {
        let other = f.grant("script", "cmd2", 22).expect("a free part");
        f.release("script", &other, 22).expect("release");
    }
    assert!(told(&f), "however many leases ended since");
    assert!(ended(&f).len() <= 16);
    f.run("model", Command::Detach, 23).expect("detach");
    assert!(!told(&f));
}
