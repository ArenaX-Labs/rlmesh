use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::Bytes;
use rlmesh_session::address::{AddressKey, SessionAddress};
use rlmesh_session::auth::HostIdentity;
use rlmesh_session::edge::{Due, EdgeMode, Robot};
use rlmesh_session::transport::open_local_listener;
use rlmesh_session::wire::{
    AuthoritySnapshot, ChannelId, Fingerprint, InputRange, Mode, PriorityClass, ReasonCode, Role,
};
use rlmesh_session::{
    ChunkDraft, HostConfig, Participant, SessionError, SessionHost, SessionServer, Transport,
    TransportConfig, sdk,
};

const WAIT: Duration = Duration::from_secs(20);
const CART: &str = r#"{
    "wheel": {"kind": "joints", "count": 1, "fields": ["pos"], "hz": 50,
        "command": "velocity", "safe": "brake", "max_action_age_ms": 60000},
    "lift": {"kind": "joints", "count": 1, "fields": ["pos"], "hz": 50,
        "command": "velocity", "safe": "stop", "max_action_age_ms": 60000}}"#;

async fn wait_until(what: &str, done: impl FnMut() -> bool) {
    assert!(came(done).await, "timed out waiting for {what}");
}

async fn came(mut done: impl FnMut() -> bool) -> bool {
    let mut poll = tokio::time::interval(Duration::from_millis(5));
    let asked = async {
        while !done() {
            poll.tick().await;
        }
    };
    tokio::time::timeout(WAIT, asked).await.is_ok()
}

async fn host(
    transport: Transport,
    address: &SessionAddress,
    identity: Arc<HostIdentity>,
) -> SessionHost {
    let mut config = HostConfig::new(address.tenant.clone(), address.session);
    config.identity = identity;
    config.health_log = None;
    // A driver on a busy machine keeps its lease until its first command.
    config.lease_grace = Duration::from_secs(2);
    config.presence_grace = Duration::from_secs(2);
    SessionHost::start(transport, config).await.expect("host")
}

async fn new_host() -> (SessionHost, SessionAddress, Arc<HostIdentity>) {
    let (transport, base) = open_local_listener("127.0.0.1".parse().expect("ip"))
        .await
        .expect("transport");
    let mut address = SessionAddress::new(base, "cart").expect("address");
    let identity = HostConfig::new(address.tenant.clone(), address.session).identity;
    address.key = Some(AddressKey::of(&identity));
    let host = host(transport, &address, identity.clone()).await;
    (host, address, identity)
}

struct Cart {
    host: SessionHost,
    identity: Arc<HostIdentity>,
    address: SessionAddress,
    slot: sdk::RobotSlot,
    controller: Participant,
}

impl Cart {
    async fn driven() -> Self {
        let (host, address, identity) = new_host().await;
        let robot = sdk::connect_robot(&address, "cart", CART, WAIT)
            .await
            .expect("declare");
        let model = PriorityClass::Model;
        let controller = address
            .join_with("driver", vec![Role::Controller], model, WAIT, |_| {})
            .await
            .expect("controller");
        let cart = Self {
            host,
            identity,
            address,
            slot: Arc::new(Mutex::new(Some(Arc::new(robot)))),
            controller,
        };
        cart.drive().await;
        cart
    }

    fn keep_joined(&self) -> tokio::task::JoinHandle<()> {
        let (slot, address) = (self.slot.clone(), self.address.clone());
        sdk::keep_joined(slot, address, "cart".into(), CART.into())
    }

    fn robot(&self) -> Arc<Robot> {
        self.slot.lock().expect("slot").clone().expect("a robot")
    }

    fn due(&self, path: &str) -> Option<Due> {
        self.robot().due(path).expect("a commanded part")
    }

    async fn drive(&self) {
        let driven = || self.due("wheel").is_some_and(|d| d.action.is_some());
        self.command_until(driven).await;
    }

    async fn command_until(&self, mut done: impl FnMut() -> bool) {
        let robot = self.robot();
        let me = robot.participant().id().clone();
        let wheel: ChannelId = robot.part("wheel").expect("a part").channel;
        let controller = &self.controller;
        for p in [robot.participant(), controller] {
            p.wait_for("the clocks", WAIT, |s| {
                s.clock(&me).is_some() && s.clock(controller.id()).is_some()
            })
            .await
            .expect("clocks");
        }
        controller
            .declare_binding(
                Fingerprint::from(u64::from(wheel.0)),
                "{}",
                vec![wheel],
                0.0,
            )
            .await
            .expect("bind");
        controller.arm().await.expect("arm");
        controller.rearm(&me).await.expect("rearm");
        let lease = controller.grant_lease(wheel, None).await.expect("lease");
        let tx = controller.chunk_publisher(&lease).await.expect("publisher");
        let driven = came(|| {
            let now = controller.session_now_ns();
            // Its key may still be on its way.
            let _ = tx.send(ChunkDraft {
                based_on: vec![InputRange::one(ChannelId(99), 1)],
                t0_ns: now,
                dt_ns: 60_000_000_000,
                replace_from_ns: now,
                valid_until_ns: now + 60_000_000_000,
                actions: Bytes::from([3.0_f32.to_le_bytes(), [0; 4]].concat()),
                tick: 0,
            });
            done()
        })
        .await;
        let known = controller.authority().expect("a session");
        assert!(
            driven,
            "no velocity. mode {:?}, leases {:?}, held {:?}, ended {:?}, the edge {:?}",
            known.mode,
            known.leases,
            known.held,
            known.ended,
            robot.edge_stats("wheel"),
        );
    }

    async fn dropped_and_back(&self) {
        let before = self.robot();
        before.participant().set_heartbeats_enabled(false);
        self.back(&before).await;
    }

    async fn back(&self, before: &Arc<Robot>) {
        let again = || !Arc::ptr_eq(&self.robot(), before);
        wait_until("the cart joined again", again).await;
    }

    async fn stop_and_clear(&self) {
        let robot = self.robot();
        robot.estop("pin");
        robot.clear_estop();
        let first = answer(self.due("wheel"));
        let braked = matches!(first, Some((EdgeMode::Safe | EdgeMode::Estop, "brake")));
        assert!(braked, "{first:?}");
        // The host stops the session for it, and then every tick brakes.
        robot
            .participant()
            .wait_for("the host's stop", WAIT, |s| s.mode == Mode::Estop)
            .await
            .expect("the host hears the stop");
        assert_eq!(answer(self.due("wheel")), Some((EdgeMode::Estop, "brake")));
    }

    fn assert_brakes_once(&self) {
        assert_eq!(answer(self.due("wheel")), Some((EdgeMode::Safe, "brake")));
        assert_eq!(answer(self.due("wheel")), None);
        assert_eq!(answer(self.due("lift")), None, "nothing ever drove it");
    }
}

fn answer(due: Option<Due>) -> Option<(EdgeMode, &'static str)> {
    let due = due?;
    let safe = match (due.action.is_some(), due.safe.as_deref()) {
        (true, _) => "command",
        (false, Some("brake")) => "brake",
        other => panic!("{other:?}"),
    };
    Some((due.mode, safe))
}

#[tokio::test(flavor = "multi_thread")]
async fn a_robot_that_loses_its_host_brakes_and_still_takes_a_local_e_stop() {
    let cart = Cart::driven().await;
    let robot = cart.robot();
    cart.host.shutdown().await;
    let due = || answer(robot.due("wheel").expect("a commanded part"));
    wait_until("the wheel braked", || {
        due() == Some((EdgeMode::Safe, "brake"))
    })
    .await;
    robot.estop("pin");
    assert_eq!(due(), Some((EdgeMode::Estop, "brake")));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_robot_that_lost_its_host_takes_a_local_e_stop_at_once() {
    let cart = Cart::driven().await;
    let robot = cart.robot();
    cart.host.shutdown().await;
    robot.estop("pin");
    let due = robot.due("wheel").expect("a commanded part");
    assert_eq!(answer(due), Some((EdgeMode::Estop, "brake")));
}

#[tokio::test(flavor = "multi_thread")]
async fn an_e_stop_cleared_before_the_next_tick_still_brakes() {
    let cart = Cart::driven().await;
    cart.stop_and_clear().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_robot_that_rejoined_while_its_loop_was_blocked_brakes_first() {
    let cart = Cart::driven().await;
    let keeper = cart.keep_joined();
    cart.dropped_and_back().await;
    cart.dropped_and_back().await;
    cart.assert_brakes_once();
    keeper.abort();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_robot_that_rejoined_a_restarted_host_brakes_first() {
    let mut cart = Cart::driven().await;
    let before = cart.robot();
    cart.host.shutdown().await;
    let mut again = tokio::time::interval(Duration::from_millis(50));
    let reopened = tokio::time::timeout(WAIT, async {
        loop {
            again.tick().await;
            if let Ok(transport) =
                Transport::open(&TransportConfig::host_tcp(cart.address.base)).await
            {
                return transport;
            }
        }
    });
    let transport = reopened.await.expect("the port back");
    cart.host = host(transport, &cart.address, cart.identity.clone()).await;
    wait_until("the host seen again, its restart missed", || {
        before.participant().host_lost().is_none()
    })
    .await;
    let keeper = cart.keep_joined();
    cart.back(&before).await;
    cart.assert_brakes_once();
    keeper.abort();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_robot_whose_name_another_process_took_brakes() {
    let cart = Cart::driven().await;
    let mine = cart.robot();
    mine.participant().withdraw();
    let taker = sdk::connect_robot(&cart.address, "cart", CART, WAIT)
        .await
        .expect("the name was free");
    let theirs = taker.participant().generation();
    let seen = mine
        .participant()
        .wait_for("the other's attach", WAIT, |s| {
            let cart = s.participant(taker.participant().id());
            cart.is_some_and(|p| Some(p.generation) == theirs)
        });
    seen.await.expect("the takeover");
    assert_eq!(answer(cart.due("wheel")).map(|(_, a)| a), Some("brake"));

    cart.keep_joined().await.expect("it gives the name up");
    assert!(Arc::ptr_eq(&cart.robot(), &mine));
    let told = |result: Result<(), SessionError>| {
        let err = result.expect_err("the program is told");
        assert!(
            matches!(&err, SessionError::TakenOver(name) if name == "cart"),
            "{err}"
        );
    };
    let publish = || mine.publish("wheel", 0, &[&0.0_f32.to_le_bytes()]);
    assert!(matches!(publish(), Ok(None)), "the wheel brakes first");
    assert_eq!(answer(cart.due("lift")), None);
    assert_eq!(answer(cart.due("wheel")), Some((EdgeMode::Safe, "brake")));
    told(mine.due("wheel").map(|_| ()));
    told(mine.due("lift").map(|_| ()));
    told(publish().map(|_| ()));
    drop(mine);
    let robot = cart.slot.lock().expect("slot").take().expect("the robot");
    sdk::close_robot(robot).await.expect("it closes");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_robot_closed_while_driven_owes_its_loop_one_brake() {
    let cart = Cart::driven().await;
    let mine = cart.robot();
    let parting = sdk::Parting::default();
    assert!(parting.close(&cart.slot).is_some());
    assert!(cart.slot.lock().expect("slot").is_none());
    let late = mine.due("wheel").expect("a call that held the robot");
    assert_eq!(answer(late), Some((EdgeMode::Safe, "brake")));
    assert_eq!(answer(parting.due("lift")), None);
    assert_eq!(
        answer(parting.due("wheel")),
        Some((EdgeMode::Safe, "brake"))
    );
    assert_eq!(answer(parting.due("wheel")), None);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_robot_another_follows_drives_nothing_more() {
    let cart = Cart::driven().await;
    let next = sdk::connect_robot(&cart.address, "cart-2", CART, WAIT)
        .await
        .expect("declare");
    next.follow(&cart.robot());
    assert_eq!(answer(cart.due("wheel")), Some((EdgeMode::Safe, "brake")));
    let first = next.due("wheel").expect("a commanded part");
    assert_eq!(answer(first), Some((EdgeMode::Safe, "brake")));
    assert_eq!(answer(next.due("lift").expect("a commanded part")), None);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_robot_that_rejoined_is_driven_again_though_an_earlier_e_stop_was_cleared() {
    let cart = Cart::driven().await;
    let keeper = cart.keep_joined();
    cart.stop_and_clear().await;
    let cleared = cart.controller.wait_for("the clear", WAIT, |s| {
        s.mode_reason.code == ReasonCode::EstopCleared
    });
    cleared.await.expect("the clear");
    cart.controller.disarm().await.expect("disarm");
    cart.drive().await;

    cart.dropped_and_back().await;
    cart.drive().await;
    keeper.abort();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_robot_keeps_hearing_a_host_with_nothing_to_say() {
    let cart = Cart::driven().await;
    let robot = cart.robot();
    for _ in 0..5 {
        let heard = robot.participant().host_heard_ns();
        wait_until("the host heard again", || {
            robot.participant().host_heard_ns() > heard
        })
        .await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stop_cleared_while_the_robot_was_away_still_needs_a_disarm_and_an_arm() {
    let cart = Cart::driven().await;
    let next = sdk::connect_robot(&cart.address, "cart-2", CART, WAIT)
        .await
        .expect("declare");
    let next = Arc::new(next);
    let away = cart.robot();
    away.participant().withdraw();
    let me = away.participant().id().clone();
    wait_until("the host dropped it, and hears no stop from it", || {
        let snapshot = cart.host.snapshot();
        !snapshot.participant(&me).is_some_and(|p| p.present)
    })
    .await;
    away.estop("pin");
    away.clear_estop();
    next.follow(&away);
    *cart.slot.lock().expect("slot") = Some(next.clone());
    cart.assert_brakes_once();

    let taken_in = || next.edge_stats("wheel").expect("an edge").accepted > 0;
    cart.command_until(taken_in).await;
    assert_eq!(answer(cart.due("wheel")), None, "behind the stop");

    cart.controller.disarm().await.expect("disarm");
    cart.drive().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_programs_own_stop_goes_with_its_robot_to_another_host_and_a_sessions_does_not() {
    let cart = Cart::driven().await;
    let robot = cart.robot();
    let stopped = || robot.participant().estop_latched();
    let _ = cart.controller.estop("from the session").await;
    wait_until("the session's stop", stopped).await;
    let (other, address, _) = new_host().await;
    let connect = || sdk::connect_robot(&address, "cart", CART, WAIT);
    let moved = connect().await.expect("declare");
    assert!(!moved.participant().estop_latched());
    assert!(!other.snapshot().estop_latched);
    drop(moved);

    robot.clear_estop();
    robot.estop("pin");
    let moved = connect().await.expect("declare");
    assert!(moved.participant().estop_latched());
    assert!(other.snapshot().estop_latched);
    let cleared = moved.clear_estop().wait().await;
    cleared.expect("its own stop");
    assert!(!other.snapshot().estop_latched);
    assert!(stopped(), "the first robot is still open, and stopped");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_sessions_stop_stays_out_of_another_session_of_its_host() {
    let cart = Cart::driven().await;
    let _ = cart.controller.estop("from the session").await;
    wait_until("the stop", || cart.robot().participant().estop_latched()).await;
    let (transport, base) = open_local_listener("127.0.0.1".parse().expect("ip"))
        .await
        .expect("transport");
    let mut address = SessionAddress::new(base, "elsewhere").expect("address");
    address.key = cart.address.key.clone();
    let other = host(transport, &address, cart.identity.clone()).await;
    let moved = sdk::connect_robot(&address, "cart", CART, WAIT).await;
    let moved = moved.expect("declare");
    assert!(!moved.participant().estop_latched());
    assert!(!other.snapshot().estop_latched);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_clear_with_nothing_to_clear_stops_no_session_after_a_rejoin() {
    let cart = Cart::driven().await;
    let van = sdk::connect_robot(&cart.address, "van", CART, WAIT).await;
    let van = van.expect("declare");
    let keeper = cart.keep_joined();
    cart.robot().estop("pin");
    let cleared = cart.robot().clear_estop().wait().await;
    cleared.expect("its own stop");
    cart.dropped_and_back().await;
    cart.controller.disarm().await.expect("disarm");
    cart.controller.arm().await.expect("arm");
    let cleared = cart.robot().clear_estop().wait().await;
    cleared.expect("nothing to clear");
    let nothing = van.clear_estop().wait().await;
    nothing.expect("nothing to clear");
    assert_eq!(cart.host.snapshot().mode, Mode::Armed);
    keeper.abort();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stop_is_not_confirmed_while_the_robot_is_still_braking() {
    let cart = Cart::driven().await;
    let robot = cart.robot();
    let van = sdk::connect_robot(&cart.address, "van", CART, WAIT).await;
    let van = van.expect("declare");
    let both = || {
        cart.controller
            .authority()
            .is_some_and(|s| s.parts.len() == 4)
    };
    wait_until("both robots", both).await;
    let (go, hangs) = std::sync::mpsc::channel::<()>();
    let ticking = std::thread::spawn(move || {
        let mut braked = false;
        while !braked {
            let _ = robot.due("lift");
            let due = robot.due("wheel").expect("a commanded part");
            if due.is_some_and(|d| d.safe.is_some()) {
                let _ = hangs.recv();
                braked = true;
            }
        }
        robot.due("lift").expect("a commanded part");
        robot.due("wheel").expect("a commanded part");
    });
    let mut tick = tokio::time::interval(Duration::from_millis(5));
    let vans = async {
        loop {
            tick.tick().await;
            for part in ["lift", "wheel"] {
                van.due(part).expect("a commanded part");
            }
        }
    };
    let stopped = tokio::select! {
        stopped = cart.controller.estop("x") => stopped,
        () = vans => unreachable!("it ticks for ever"),
    };
    let unconfirmed = stopped.expect_err("it hangs");
    // Its only tick in the stop may have come before anyone listened.
    let named = unconfirmed.to_string();
    let cart = "the e-stop is set; not confirmed by cart (lift, wheel; ";
    assert!(named.starts_with(cart), "{named}");
    go.send(()).expect("the loop");
    ticking.join().expect("the loop");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stop_names_a_robot_that_is_out_of_reach_and_none_that_closed() {
    let cart = Cart::driven().await;
    let connect = |name| sdk::connect_robot(&cart.address, name, CART, WAIT);
    let closed = connect("van").await.expect("declare");
    let (robot, controller) = (cart.robot(), &cart.controller);
    let parts = || cart.host.snapshot().parts.len();
    assert_eq!(parts(), 4);
    sdk::close_robot(Arc::new(closed)).await.expect("close");
    assert_eq!(parts(), 2);

    robot.participant().set_heartbeats_enabled(false);
    let id = robot.participant().id();
    let gone = controller.wait_for("the loss", WAIT, |s| {
        s.participant(id).is_some_and(|r| !r.present)
    });
    gone.await.expect("the host misses it");
    let unconfirmed = controller.estop("x").await.expect_err("nobody ticks it");
    let named = unconfirmed.to_string();
    assert!(
        named.contains("by cart (wheel; unreachable for "),
        "{named}"
    );
    assert!(!named.contains("van"), "{named}");
}

/// Asks every part of `robot` what is due, for as long as `until` runs.
async fn ticking<T>(robot: &Robot, until: impl Future<Output = T>) -> T {
    let mut tick = tokio::time::interval(Duration::from_millis(5));
    let ticks = async {
        loop {
            tick.tick().await;
            for part in ["lift", "wheel"] {
                robot.due(part).expect("a commanded part");
            }
        }
    };
    tokio::select! {
        done = until => done,
        () = ticks => unreachable!("it ticks for ever"),
    }
}

/// What a stop of `by` is told, without how long a robot has been gone.
async fn told(by: &Participant) -> String {
    let stopped = by.estop("x").await;
    let told = stopped.map_or_else(|err| err.to_string(), |()| "stopped".into());
    let words: Vec<&str> = told.split(' ').collect();
    let seconds = |i: usize| words[i].parse::<u64>().is_ok();
    let kept = (0..words.len()).map(|i| if seconds(i) { "n" } else { words[i] });
    kept.collect::<Vec<_>>().join(" ")
}

const NOBODY: &str = "the e-stop is set; no robot is there to confirm it";
const GONE: &str =
    "the e-stop is set; not confirmed by cart (wheel; unreachable for n s): it may still move";

#[tokio::test(flavor = "multi_thread")]
async fn a_stop_names_a_robot_that_closed_while_it_moved_until_it_left_safe() {
    let cart = Cart::driven().await;
    let robot = cart.slot.lock().expect("slot").take().expect("a robot");
    sdk::close_robot(robot).await.expect("close");
    assert_eq!(told(&cart.controller).await, GONE);

    let back = sdk::connect_robot(&cart.address, "cart", CART, WAIT).await;
    let back = Arc::new(back.expect("declare"));
    let here = |s: &AuthoritySnapshot| s.parts.len() == 2;
    let seen = cart.controller.wait_for("it is back", WAIT, here).await;
    seen.expect("its parts");
    assert_eq!(ticking(&back, told(&cart.controller)).await, "stopped");
    sdk::close_robot(back).await.expect("close");
    assert_eq!(told(&cart.controller).await, NOBODY);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_robot_that_is_back_hides_no_part_that_it_does_not_answer_for() {
    let cart = Cart::driven().await;
    let hand = &cart.controller;
    let van = sdk::connect_robot(&cart.address, "van", CART, WAIT).await;
    let van = van.expect("declare");
    let robot = cart.slot.lock().expect("slot").take().expect("a robot");
    sdk::close_robot(robot).await.expect("close");
    let parts = |s: &AuthoritySnapshot| s.parts.len() == 2;
    let left = hand.wait_for("the van alone", WAIT, parts).await;
    left.expect("its parts");

    // The van confirms only once the cart is back, which nobody ticks.
    let back = async {
        let back = sdk::connect_robot(&cart.address, "cart", CART, WAIT).await;
        let back = back.expect("declare");
        let all = |s: &AuthoritySnapshot| s.parts.len() == 4;
        hand.wait_for("both", WAIT, all).await.expect("parts");
        ticking(
            &van,
            hand.wait_for("a while", Duration::from_millis(200), |_| false),
        )
        .await
        .expect_err("it only ticks");
        back
    };
    let (stopped, back) = tokio::join!(told(hand), back);
    assert_eq!(stopped, GONE);
    sdk::close_robot(Arc::new(back)).await.expect("close");

    let lift = CART.replace("wheel", "winch");
    let other = sdk::connect_robot(&cart.address, "cart", &lift, WAIT).await;
    let other = other.expect("declare");
    let all = |s: &AuthoritySnapshot| s.parts.len() == 4;
    hand.wait_for("both", WAIT, all).await.expect("parts");
    let ticks = async {
        let mut tick = tokio::time::interval(Duration::from_millis(5));
        loop {
            tick.tick().await;
            for part in ["lift", "winch"] {
                other.due(part).expect("a commanded part");
            }
        }
    };
    let stopped = tokio::select! {
        stopped = ticking(&van, told(hand)) => stopped,
        () = ticks => unreachable!("it ticks for ever"),
    };
    let dropped = "the e-stop is set; not confirmed by cart (wheel; no program answers for this any \
                   more, and restarting the session's host clears it): it may still move";
    assert_eq!(stopped, dropped);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stop_waits_for_the_safe_functions_of_a_loop_that_reports_them() {
    let cart = Cart::driven().await;
    let robot = cart.robot();
    robot.reports_safe(true);
    let only =
        "the e-stop is set; not confirmed by cart (wheel; not made safe yet): it may still move";
    robot.made_safe("wheel", true).expect("a part");
    let lift = async {
        let applied = || robot.standing().len() == 2;
        wait_until("the stop at both parts", applied).await;
        robot.made_safe("lift", true).expect("a part");
        robot.made_safe("wheel", false).expect("a part");
    };
    let stopped = async { tokio::join!(told(&cart.controller), lift).0 };
    assert_eq!(ticking(&robot, stopped).await, only);
    robot.made_safe("wheel", true).expect("a part");
    assert_eq!(ticking(&robot, told(&cart.controller)).await, "stopped");
}

/// What a stop of `by` is told while `robot` is in a control loop whose safe functions fail.
async fn told_while_it_fails(robot: &Robot, by: &Participant) -> String {
    robot.reports_safe(true);
    let mut tick = tokio::time::interval(Duration::from_millis(5));
    let failing = async {
        loop {
            tick.tick().await;
            for part in ["lift", "wheel"] {
                robot.due(part).expect("a commanded part");
                robot.made_safe(part, false).expect("a part");
            }
        }
    };
    tokio::select! {
        told = told(by) => told,
        () = failing => unreachable!("it fails for ever"),
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stop_is_not_confirmed_after_a_safe_function_failed_whatever_its_program_does_next() {
    enum Next {
        Nothing,
        AnotherBlock,
        Closes,
        ClosesAndJoinsAgain,
        Ends,
    }
    use Next::*;
    let mut cases = tokio::task::JoinSet::new();
    for (next, named) in [
        (
            Nothing,
            "(lift, wheel; no control loop is running, or it hangs)",
        ),
        (AnotherBlock, "(lift, wheel; not made safe yet)"),
        (Closes, "(wheel; unreachable for n s)"),
        (ClosesAndJoinsAgain, "(lift, wheel; not made safe yet)"),
        (Ends, "(wheel; unreachable for n s)"),
    ] {
        cases.spawn(async move {
            let cart = Cart::driven().await;
            let hand = &cart.controller;
            told_while_it_fails(&cart.robot(), hand).await;
            cart.robot().reports_safe(false);
            let take = || cart.slot.lock().expect("slot").take().expect("a robot");
            let told = match next {
                Nothing => {
                    // The loop's last ticks may still be on their way to the first.
                    told(hand).await;
                    told(hand).await
                }
                AnotherBlock => told_while_it_fails(&cart.robot(), hand).await,
                Closes => {
                    sdk::close_robot(take()).await.expect("close");
                    told(hand).await
                }
                ClosesAndJoinsAgain => {
                    sdk::close_robot(take()).await.expect("close");
                    let again = sdk::connect_robot(&cart.address, "cart", CART, WAIT).await;
                    let again = again.expect("declare");
                    assert!(again.owed().contains(&"wheel".to_string()));
                    told_while_it_fails(&again, hand).await
                }
                Ends => {
                    drop(take());
                    let gone = |s: &AuthoritySnapshot| s.roster.iter().any(|r| !r.present);
                    let gone = hand.wait_for("the loss", WAIT, gone).await;
                    gone.expect("the host misses it");
                    told(hand).await
                }
            };
            let end = format!("not confirmed by cart {named}: it may still move");
            assert!(told.ends_with(&end), "{told}, not {end}");
        });
    }
    while let Some(case) = cases.join_next().await {
        case.expect("a case");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stop_in_a_later_session_names_the_robot_that_an_earlier_one_lost() {
    let (transport, base) = open_local_listener("127.0.0.1".parse().expect("ip"))
        .await
        .expect("transport");
    let mut address = SessionAddress::new(base, "cart").expect("address");
    let config = HostConfig::new(address.tenant.clone(), address.session);
    address.key = Some(AddressKey::of(&config.identity));
    let server = SessionServer::start(transport, config).await;
    let server = server.expect("server");
    let operator = || async {
        let priority = PriorityClass::Operator;
        let joined = address.join_with("hand", vec![Role::Controller], priority, WAIT, |_| {});
        joined.await.expect("operator")
    };
    let over = || async {
        while !server.sessions().await.is_empty() {
            tokio::task::yield_now().await;
        }
    };

    let robot = sdk::connect_robot(&address, "cart", CART, WAIT).await;
    let robot = robot.expect("declare");
    let hand = operator().await;
    let wheel = robot.part("wheel").expect("a part").channel;
    let binding = Fingerprint::from(1);
    let bound = hand.declare_binding(binding, "{}", vec![wheel], 0.0).await;
    bound.expect("bind");
    hand.arm().await.expect("arm");
    hand.rearm(robot.participant().id()).await.expect("rearm");
    hand.grant_lease(wheel, None).await.expect("lease");
    drop(robot);
    hand.close().await;
    over().await;

    let hand = operator().await;
    assert_eq!(told(&hand).await, GONE);
    hand.detach().await.expect("detach");
    over().await;
    let hand = operator().await;
    assert!(hand.authority().is_some_and(|s| s.estop_latched));
    assert_eq!(told(&hand).await, GONE, "nothing has made it safe since");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stop_pressed_while_the_robot_joins_another_host_goes_with_it() {
    let cart = Cart::driven().await;
    let (transport, base) = open_local_listener("127.0.0.1".parse().expect("ip"))
        .await
        .expect("transport");
    let mut address = SessionAddress::new(base, "cart").expect("address");
    let identity = HostConfig::new(address.tenant.clone(), address.session).identity;
    address.key = Some(AddressKey::of(&identity));
    let joining = tokio::spawn({
        let address = address.clone();
        async move { sdk::connect_robot(&address, "cart", CART, WAIT).await }
    });
    let here = || transport.control().liveliness().get("**");
    while here().await.expect("ask").recv_async().await.is_err() {}
    cart.robot().estop("pin");
    let other = host(transport.clone(), &address, identity).await;
    let moved = joining.await.expect("join").expect("declare");
    assert!(moved.participant().estop_latched());
    wait_until("its host", || other.snapshot().estop_latched).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_rejoin_brings_back_no_stop_that_was_cleared() {
    let cart = Cart::driven().await;
    let (_other, address, _) = new_host().await;
    let old = sdk::connect_robot(&address, "cart", CART, WAIT).await;
    let old = old.expect("declare");
    old.estop("pin");
    let keeper = cart.keep_joined();
    cart.dropped_and_back().await;
    assert!(!cart.robot().participant().estop_latched());
    assert!(!cart.host.snapshot().estop_latched);
    assert!(old.participant().estop_latched());
    keeper.abort();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stop_outlives_a_host_that_comes_back_with_another_key() {
    let mut cart = Cart::driven().await;
    cart.robot().estop("pin");
    let (other, address, _) = new_host().await;
    cart.address = address;
    let keeper = cart.keep_joined();
    cart.dropped_and_back().await;
    assert!(cart.robot().participant().estop_latched());
    assert!(other.snapshot().estop_latched);
    keeper.abort();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stop_names_a_robot_that_leaves_before_it_confirmed() {
    let Cart {
        host: _host,
        slot,
        controller,
        ..
    } = Cart::driven().await;
    let robot = slot.lock().expect("slot").take().expect("a robot");
    let mut signalled = controller.watch();
    let (stopped, ()) = tokio::join!(controller.estop("x"), async {
        let set = signalled.wait_for(|s| s.as_ref().is_some_and(|s| s.estop_latched));
        drop(set.await.expect("the session's stop"));
        sdk::close_robot(robot).await.expect("close");
    });
    let named = stopped.expect_err("nobody ticked it").to_string();
    let gone = "by cart (wheel; unreachable for ";
    assert!(named.contains(gone), "{named}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_host_hears_of_a_stop_pressed_on_the_old_robot_while_it_rejoins() {
    let cart = Cart::driven().await;
    let keeper = cart.keep_joined();
    let old = cart.robot();
    let id = old.participant().id();
    let generation = || {
        let snapshot = cart.host.snapshot();
        let robot = snapshot.participant(id).filter(|r| r.present);
        robot.map(|r| r.generation)
    };
    let first = generation();
    old.participant().set_heartbeats_enabled(false);
    while generation().is_none_or(|now| Some(now) == first) {
        tokio::task::yield_now().await;
    }
    old.estop("pin");
    cart.back(&old).await;
    assert!(cart.robot().participant().estop_latched());
    wait_until("the host's stop", || cart.host.snapshot().estop_latched).await;
    keeper.abort();
}
