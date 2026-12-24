use super::*;
use crate::wire::{
    ClockMapping, CtlError, CtlStatus, Epoch, Fingerprint, LastStop, LeaseEnd, LeaseToken,
    PartSpec, ParticipantInfo, PriorityClass, Reason, ReasonCode, Role, SessionId,
};

const MS: i64 = 1_000_000;
const PART: ChannelId = ChannelId(3);

fn id(name: &str) -> ParticipantId {
    ParticipantId::new(name).expect("id")
}

fn lease(holder: &str, priority: PriorityClass, token: u64) -> Lease {
    Lease {
        channel: PART,
        holder: id(holder),
        priority,
        token: LeaseToken(token),
        ttl_ns: 300 * MS as u64,
        granted_ns: 0,
        expires_ns: 10_000 * MS,
        binding: Fingerprint::from(7),
        key_id: 0,
    }
}

fn end(lease: Lease, code: ReasonCode, revision: u64) -> LeaseEnd {
    LeaseEnd {
        lease,
        reason: Reason {
            revision,
            ..Reason::new(code)
        },
        by: None,
        to: None,
    }
}

fn snapshot(revision: u64, leases: Vec<Lease>, ended: Vec<LeaseEnd>) -> AuthoritySnapshot {
    AuthoritySnapshot {
        session: SessionId::new(),
        epoch: Epoch(1),
        revision,
        mode: Mode::Active,
        estop_latched: false,
        roster: Vec::new(),
        leases,
        clocks: Vec::new(),
        host_ns: revision.cast_signed() * MS,
        parts: Vec::new(),
        protocol_minor: 0,
        supports: Vec::new(),
        clock_mode: ClockMode::Wall,
        tick_ns: 0,
        bindings: Vec::new(),
        contract: BTreeMap::new(),
        demands: Vec::new(),
        mode_reason: Reason::default(),
        ended,
        last_stop: LastStop::default(),
        held: Vec::new(),
        left: Vec::new(),
    }
}

fn reply(result: Result<(), CtlError>, state: AuthoritySnapshot) -> CtlReply {
    CtlReply {
        request_id: 0,
        leases: state.leases.clone(),
        result,
        state,
        keys: Vec::new(),
    }
}

struct Race {
    model: ParticipantId,
    leases: Leases,
    taken: AuthoritySnapshot,
    handed_back: AuthoritySnapshot,
}

fn race() -> Race {
    let model = id("model");
    let leases = Leases::new(&model, &[PART], None, Arc::default());
    let held = lease("model", PriorityClass::Model, 1);
    let operator = lease("operator", PriorityClass::Operator, 2);
    let granted = reply(Ok(()), snapshot(1, vec![held.clone()], Vec::new()));
    let _ = leases.group().request_some(&[PART], held.binding, None, 0);
    leases.on_grant_reply(&model, &[PART], &granted, None, MS);
    let _ = leases
        .group()
        .request_some(&[PART], held.binding, None, 400 * MS);
    let preempted = LeaseEnd {
        by: Some(operator.clone()),
        ..end(held, ReasonCode::Preempted, 2)
    };
    let returned = LeaseEnd {
        to: Some(model.clone()),
        ..end(operator.clone(), ReasonCode::Released, 3)
    };
    Race {
        model,
        leases,
        taken: snapshot(2, vec![operator], vec![preempted.clone()]),
        handed_back: snapshot(3, Vec::new(), vec![preempted, returned]),
    }
}

fn busy() -> CtlError {
    CtlError::new(CtlStatus::LeaseBusy, "held by operator at Operator")
}

fn handed_back(leases: &Leases) -> usize {
    leases
        .events
        .lock()
        .expect("events")
        .iter()
        .filter(|e| matches!(e, RunEvent::HandedBack { .. }))
        .count()
}

#[test]
fn a_refusal_taken_in_after_the_hand_back_leaves_the_part_resumed() {
    let Race {
        model,
        leases,
        taken,
        handed_back: back,
    } = race();
    leases.apply(&model, &back, None, 410 * MS);
    assert!(leases.parked().is_empty(), "handed back");
    assert_eq!(handed_back(&leases), 1);
    let refused = reply(Err(busy()), taken);
    leases.on_grant_reply(&model, &[PART], &refused, None, 420 * MS);
    assert!(leases.parked().is_empty(), "{:?}", leases.parked());
    assert_eq!(handed_back(&leases), 1);
}

#[test]
fn a_refusal_taken_in_before_the_hand_back_parks_until_it() {
    let Race {
        model,
        leases,
        taken,
        handed_back: back,
    } = race();
    let refused = reply(Err(busy()), taken);
    leases.on_grant_reply(&model, &[PART], &refused, None, 410 * MS);
    let parked: Vec<String> = leases.parked().iter().map(|p| p.by.to_string()).collect();
    assert_eq!(parked, ["operator"]);
    leases.apply(&model, &back, None, 420 * MS);
    assert!(leases.parked().is_empty(), "{:?}", leases.parked());
    assert_eq!(handed_back(&leases), 1);
}

fn info(name: &str, present: bool) -> ParticipantInfo {
    ParticipantInfo {
        id: id(name),
        name: name.into(),
        roles: vec![Role::Embodiment],
        priority: PriorityClass::Operator,
        attached_ns: 0,
        protocol_minor: 0,
        supports: Vec::new(),
        requires: Vec::new(),
        workflow_edition: String::new(),
        present,
        left: None,
        device: "local".into(),
        generation: 1,
    }
}

fn mapped(name: &str) -> ClockMapping {
    ClockMapping {
        participant: id(name),
        offset_ns: 0,
        error_ns: 0,
        rtt_ns: 0,
        sample_ns: 0,
        drift_bound_ppm: 0.0,
    }
}

fn arm(robot: &str, channel: u32) -> PartSpec {
    let mut part = crate::spec::normalise(
        &id(robot),
        crate::wire::version::SPEC_VERSION,
        r#"{"arm": {"kind": "joints", "count": 2, "hz": 100, "command": "position", "safe": "stop"}}"#,
    )
    .expect("part")
    .remove(0);
    part.channel = ChannelId(channel);
    part
}

#[test]
fn the_clocks_to_wait_for_are_this_controllers_and_each_present_robots_once() {
    let me = id("model");
    let channels = [ChannelId(1), ChannelId(2), ChannelId(3), ChannelId(4)];
    let roster = vec![
        info("a", true),
        info("b", true),
        info("gone", false),
        info("model", true),
    ];
    let mut view = snapshot(1, Vec::new(), Vec::new());
    view.roster = roster;
    view.parts = vec![arm("a", 1), arm("a", 2), arm("b", 3), arm("gone", 4)];
    let cases: [(&str, ClockMode, Vec<&str>, Vec<&str>); 4] = [
        (
            "all mapped",
            ClockMode::Wall,
            vec!["a", "b", "model"],
            vec![],
        ),
        ("one robot", ClockMode::Wall, vec!["b", "model"], vec!["a"]),
        (
            "the controller",
            ClockMode::Wall,
            vec!["a"],
            vec!["model", "b"],
        ),
        ("not wall", ClockMode::Virtual, vec![], vec![]),
    ];
    for (case, mode, clocks, unmapped) in cases {
        view.clock_mode = mode;
        view.clocks = clocks.into_iter().map(mapped).collect();
        let got: Vec<&str> = unmapped_clocks(&view, &me, &channels)
            .into_iter()
            .map(ParticipantId::as_str)
            .collect();
        assert_eq!(got, unmapped, "{case}");
    }
}

#[test]
fn a_hand_back_resumes_only_the_parts_its_giver_took() {
    let model = id("model");
    let (a, b) = (ChannelId(3), ChannelId(4));
    let operator = lease("operator", PriorityClass::Operator, 2);
    let parked = |part: ChannelId, by: &str| Parked {
        part: part.to_string(),
        by: id(by),
        priority: PriorityClass::Operator,
    };
    let cases = [
        (
            vec![parked(a, "operator"), parked(b, "operator")],
            vec![parked(b, "operator")],
        ),
        (vec![parked(a, "safety")], vec![parked(a, "safety")]),
    ];
    for (before, after) in cases {
        let leases = Leases::new(&model, &[a, b], None, Arc::default());
        leases.parked().extend(before);
        let returned = LeaseEnd {
            to: Some(model.clone()),
            ..end(operator.clone(), ReasonCode::Released, 3)
        };
        leases.apply(&model, &snapshot(3, Vec::new(), vec![returned]), None, MS);
        assert_eq!(*leases.parked(), after);
    }
}

static LOST_GATE: Mutex<Option<LostGate>> = Mutex::new(None);

struct LostGate {
    arrived: std::sync::mpsc::Sender<()>,
    go: Arc<Mutex<std::sync::mpsc::Receiver<()>>>,
}

/// Stops `lost` just before it takes the senders, while a test holds the gate.
pub(super) fn before_lost_takes_senders() {
    let gate = LOST_GATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .as_ref()
        .map(|gate| (gate.arrived.clone(), gate.go.clone()));
    if let Some((arrived, go)) = gate {
        let _ = arrived.send(());
        let _ = go
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .recv();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_lease_lost_while_a_rebind_installs_the_next_keeps_the_next_ones_sender() {
    let driver = id("driver");
    let leases = Arc::new(Leases::new(&driver, &[PART], None, Arc::default()));
    let first = lease("driver", PriorityClass::Model, 2);
    let _ = leases.group().request_some(&[PART], first.binding, None, 0);
    let granted = reply(Ok(()), snapshot(1, vec![first.clone()], Vec::new()));
    leases.on_grant_reply(&driver, &[PART], &granted, None, MS);
    let transport =
        crate::transport::Transport::open(&crate::transport::TransportConfig::shared(&[], &[]))
            .await
            .expect("transport");
    let clock = crate::clock::MonotonicClock::with_anchor(std::time::Instant::now(), 0).shared();
    let sender = async |lease: &Lease| {
        ChunkPublisher::declare(
            &transport,
            "c/robot/arm".into(),
            arm("robot", PART.0),
            driver.clone(),
            lease,
            Epoch(1),
            ClockMode::Wall,
            clock.clone(),
            crate::participant::Sealer::detached(),
        )
        .await
        .expect("sender")
    };
    let sending = sender(&first).await;
    leases.publishers().insert(PART, sending);

    let next = Lease {
        token: LeaseToken(3),
        binding: Fingerprint::from(8),
        ..first.clone()
    };
    let reissued = snapshot(2, vec![next.clone()], Vec::new());
    let (arrived, at_gate) = std::sync::mpsc::channel();
    let (go, gone) = std::sync::mpsc::channel();
    *LOST_GATE.lock().expect("gate") = Some(LostGate {
        arrived,
        go: Arc::new(Mutex::new(gone)),
    });
    let losing = std::thread::spawn({
        let (leases, driver, reissued) = (leases.clone(), driver.clone(), reissued.clone());
        move || leases.apply(&driver, &reissued, None, 2 * MS)
    });
    at_gate.recv().expect("lost reached the senders");
    let mut group = LeaseGroup::new(&driver, &[PART], 0);
    let _ = group.request_some(&[PART], next.binding, None, 2 * MS);
    group.on_reply_some(&[PART], &reply(Ok(()), reissued), None, 2 * MS);
    *leases.group() = group;
    let unopened = leases.sending(2 * MS);
    assert!(
        unopened.is_empty(),
        "sent under an earlier lease: {unopened:?}"
    );
    let sending = sender(&next).await;
    leases.publishers().insert(PART, sending);
    go.send(()).expect("go");
    losing.join().expect("apply");
    *LOST_GATE.lock().expect("gate") = None;

    let held = leases.group().lease(PART, 2 * MS).map(|l| l.token);
    let sending = leases.publishers().get(&PART).map(ChunkPublisher::token);
    assert_eq!(held, Some(LeaseToken(3)));
    assert_eq!(
        sending, held,
        "the lease held has no sender, so every chunk is dropped while the lease looks held"
    );
}

fn parked(leases: &Leases) -> Vec<String> {
    leases.parked().iter().map(|p| p.part.clone()).collect()
}

/// `on_grant_reply` for a request `leases` sends now.
fn asks(leases: &Leases, me: &ParticipantId, channels: &[ChannelId], reply: &CtlReply, now: i64) {
    let binding = Fingerprint::from(7);
    let _ = leases.group().request_some(channels, binding, None, now);
    leases.on_grant_reply(me, channels, reply, None, now);
}

#[test]
fn a_part_stays_parked_until_its_own_lease_is_granted() {
    const OTHER: ChannelId = ChannelId(4);
    let model = id("model");
    let leases = Leases::new(&model, &[PART, OTHER], None, Arc::default());
    let of = |holder: &str, priority, channel, token| Lease {
        channel,
        ..lease(holder, priority, token)
    };
    let mine = |channel, token| of("model", PriorityClass::Model, channel, token);
    let theirs = |channel, token| of("operator", PriorityClass::Operator, channel, token);
    let both = snapshot(1, vec![mine(PART, 1), mine(OTHER, 2)], Vec::new());
    asks(&leases, &model, &[PART, OTHER], &reply(Ok(()), both), MS);
    let lost = |held: Lease, by: Lease| LeaseEnd {
        by: Some(by),
        ..end(held, ReasonCode::Preempted, 2)
    };
    let ended = vec![
        lost(mine(PART, 1), theirs(PART, 3)),
        lost(mine(OTHER, 2), theirs(OTHER, 4)),
    ];
    let taken = snapshot(2, vec![theirs(PART, 3), theirs(OTHER, 4)], ended.clone());
    leases.apply(&model, &taken, None, 2 * MS);
    assert_eq!(parked(&leases).len(), 2);

    let refused = reply(Err(busy()), taken);
    asks(&leases, &model, &[PART, OTHER], &refused, 3 * MS);
    assert_eq!(parked(&leases).len(), 2);

    let one = snapshot(3, vec![mine(PART, 5), theirs(OTHER, 4)], ended);
    let granted = CtlReply {
        leases: vec![mine(PART, 5)],
        ..reply(Ok(()), one.clone())
    };
    asks(&leases, &model, &[PART], &granted, 4 * MS);
    assert!(leases.group().lease(PART, 4 * MS).is_some());
    assert_eq!(parked(&leases), [one.part_name(OTHER)]);
}

#[test]
fn a_part_whose_grant_comes_after_the_next_takeover_is_held_or_parked_never_both() {
    let Race {
        model,
        leases,
        taken,
        ..
    } = race();
    let refused = reply(Err(busy()), taken);
    leases.on_grant_reply(&model, &[PART], &refused, None, 410 * MS);
    let mine = lease("model", PriorityClass::Model, 3);
    let again = lease("operator", PriorityClass::Operator, 4);
    let preempted = LeaseEnd {
        by: Some(again.clone()),
        ..end(mine.clone(), ReasonCode::Preempted, 5)
    };
    let _ = leases
        .group()
        .request_some(&[PART], mine.binding, None, 420 * MS);
    let retaken = snapshot(5, vec![again], vec![preempted]);
    leases.apply(&model, &retaken, None, 430 * MS);
    let late = reply(Ok(()), snapshot(4, vec![mine], Vec::new()));
    leases.on_grant_reply(&model, &[PART], &late, None, 440 * MS);
    let held = |now| leases.group().lease(PART, now).is_some();
    assert_eq!((held(440 * MS), parked(&leases).len()), (true, 0));
    leases.apply(&model, &retaken, None, 450 * MS);
    assert_eq!((held(450 * MS), parked(&leases).len()), (false, 1));
}

#[test]
fn a_grant_that_ran_out_on_its_way_unparks_the_part_unless_it_was_taken_meanwhile() {
    let Race {
        model,
        leases,
        taken,
        ..
    } = race();
    let refused = reply(Err(busy()), taken);
    leases.on_grant_reply(&model, &[PART], &refused, None, 410 * MS);
    assert_eq!(parked(&leases).len(), 1);
    let mine = |token| lease("model", PriorityClass::Model, token);
    let ask = |now| {
        let mut group = leases.group();
        let _ = group.request_some(&[PART], Fingerprint::from(7), None, now);
    };

    ask(420 * MS);
    let granted = reply(Ok(()), snapshot(4, vec![mine(3)], Vec::new()));
    leases.on_grant_reply(&model, &[PART], &granted, None, 800 * MS);
    assert_eq!(leases.group().unheld(800 * MS), [PART], "it ran out");
    assert!(parked(&leases).is_empty(), "so the keeper asks again");

    ask(810 * MS);
    let theirs = lease("operator", PriorityClass::Operator, 5);
    let preempted = LeaseEnd {
        by: Some(theirs.clone()),
        ..end(mine(3), ReasonCode::Preempted, 6)
    };
    leases.apply(
        &model,
        &snapshot(6, vec![theirs], vec![preempted]),
        None,
        820 * MS,
    );
    assert_eq!(parked(&leases).len(), 1);
    let late = reply(Ok(()), snapshot(5, vec![mine(4)], Vec::new()));
    leases.on_grant_reply(&model, &[PART], &late, None, 830 * MS);
    let held = leases.group().lease(PART, 830 * MS).is_some();
    assert_eq!((held, parked(&leases).len()), (false, 1));
}

#[derive(PartialEq)]
pub(super) enum Point {
    Lease,
    Sender,
}

struct HeldBack {
    point: Point,
    controller: ParticipantId,
    channel: ChannelId,
    arrived: tokio::sync::oneshot::Sender<()>,
    go: tokio::sync::oneshot::Receiver<()>,
}

static HELD_BACK: Mutex<Vec<HeldBack>> = Mutex::new(Vec::new());

pub(super) async fn held_back(point: Point, me: &ParticipantId, channels: &[ChannelId]) {
    let gate = {
        let mut gates = HELD_BACK.lock().expect("gates");
        let here = gates.iter().position(|gate| {
            gate.point == point && &gate.controller == me && channels.contains(&gate.channel)
        });
        here.map(|i| gates.swap_remove(i))
    };
    if let Some(gate) = gate {
        let _ = gate.arrived.send(());
        let _ = gate.go.await;
    }
}

const EYE: &str = r#"{
    "eyes": {"kind": "joints", "names": ["pan", "tilt"], "fields": ["pos"], "hz": 100,
             "command": "position", "safe": "hold", "hold_max_ms": 100}
}"#;

const EYES: &str = r#"{
    "hz": 50,
    "actions": {
        "one": {"kind": "joints", "at": "eye-1:eyes", "command": "position", "hz": 100},
        "two": {"kind": "joints", "at": "eye-2:eyes", "command": "position", "hz": 100}
    }
}"#;

struct Eyes {
    controller: Controller,
    two: ChannelId,
    arrived: tokio::sync::oneshot::Receiver<()>,
    go: tokio::sync::oneshot::Sender<()>,
    _robots: Vec<crate::edge::Robot>,
    _host: crate::SessionHost,
}

async fn two_eyes_held_back_at(point: Point, name: &str) -> Eyes {
    let ip = "127.0.0.1".parse().expect("ip");
    let (transport, base) = crate::transport::open_local_listener(ip)
        .await
        .expect("transport");
    let mut address = crate::address::SessionAddress::new(base, name).expect("address");
    let mut config = crate::HostConfig::new(address.tenant.clone(), address.session);
    config.health_log = None;
    address.key = Some(crate::address::AddressKey::of(&config.identity));
    let host = crate::SessionHost::start(transport, config)
        .await
        .expect("host");
    let join = async |name: &str, role: Role, priority: PriorityClass| {
        let wait = Duration::from_secs(20);
        address
            .join_with(name, vec![role], priority, wait, |_| {})
            .await
            .expect("joined")
    };
    let mut robots = Vec::new();
    for name in ["eye-1", "eye-2"] {
        let joined = join(name, Role::Embodiment, PriorityClass::Scripted).await;
        let robot = crate::edge::Robot::declare(joined, EYE, crate::edge::EdgeConfig::default());
        robots.push(robot.await.expect("declared"));
    }
    robots[0].participant().arm().await.expect("armed");
    let joined = join(name, Role::Controller, PriorityClass::Model).await;
    let controller = Controller::bind(
        Arc::new(joined),
        &crate::spec::ControllerSpec::parse(EYES).expect("spec"),
        &crate::spec::RunOptions::named(name),
        crate::ControllerConfig::default(),
    )
    .await
    .expect("bound");
    let binding = controller.binding();
    let two = binding
        .action("two")
        .and_then(|action| action.part.as_ref());
    let two = two.expect("the second eye").channel;
    let ((arrive, arrived), (go, going)) = (
        tokio::sync::oneshot::channel(),
        tokio::sync::oneshot::channel(),
    );
    HELD_BACK.lock().expect("gates").push(HeldBack {
        point,
        controller: id(name),
        channel: two,
        arrived: arrive,
        go: going,
    });
    controller.want_leases();
    Eyes {
        controller,
        two,
        arrived,
        go,
        _robots: robots,
        _host: host,
    }
}

async fn commands_both(controller: &Controller) {
    let commanding = async {
        while controller.under().is_none() {
            tokio::task::yield_now().await;
        }
    };
    tokio::time::timeout(Duration::from_secs(20), commanding)
        .await
        .expect("every lease with its sender");
    let gaze = || {
        crate::spec::apply::Value::Tensor(crate::spec::apply::Tensor::from_f64(
            crate::wire::DType::F32,
            vec![1, 2],
            &[0.25; 2],
        ))
    };
    let values = [("one".into(), gaze()), ("two".into(), gaze())];
    let sent = controller
        .send(&values, &[], controller.participant().session_now_ns())
        .expect("sent");
    let numbered = |(_, sent): &(String, crate::Sent)| matches!(sent, crate::Sent::Seq(_));
    assert!(sent.iter().all(numbered), "{sent:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_controller_whose_second_lease_is_late_commands_neither_robot_until_it_comes() {
    let eyes = two_eyes_held_back_at(Point::Lease, "late-lease").await;
    eyes.arrived.await.expect("the second request");
    assert!(eyes.controller.holds_any() && !eyes.controller.holds());
    assert!(eyes.controller.under().is_none());

    eyes.go.send(()).expect("held back");
    commands_both(&eyes.controller).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_controller_that_holds_every_lease_commands_nothing_until_every_sender_is_open() {
    let eyes = two_eyes_held_back_at(Point::Sender, "late-sender").await;
    eyes.arrived.await.expect("the second sender");
    assert!(eyes.controller.holds());
    assert!(eyes.controller.under().is_none());

    eyes.go.send(()).expect("held back");
    commands_both(&eyes.controller).await;

    let leases = &eyes.controller.leases;
    assert!(leases.publishers().remove(&eyes.two).is_some());
    leases.wake.notify_one();
    commands_both(&eyes.controller).await;
}

#[test]
fn a_parked_part_says_when_its_taker_has_left() {
    let part = crate::controller::Parked {
        part: "arm:arm".into(),
        by: id("operator"),
        priority: PriorityClass::Operator,
    };
    let mut view = snapshot(1, Vec::new(), Vec::new());
    let gone = part.waits(Some(&view));
    assert!(
        gone.ends_with("operator has left without that, so start this run again"),
        "{gone}"
    );
    view.roster.push(info("operator", true));
    assert_eq!(part.waits(Some(&view)), part.message());
    assert_eq!(part.waits(None), part.message());
}
