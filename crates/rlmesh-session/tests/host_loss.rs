use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::Bytes;
use rlmesh_session::address::{AddressKey, SessionAddress};
use rlmesh_session::auth::HostIdentity;
use rlmesh_session::edge::{Due, EdgeMode, Robot};
use rlmesh_session::transport::open_local_listener;
use rlmesh_session::wire::{
    ChannelId, Fingerprint, InputRange, Mode, PriorityClass, ReasonCode, Role,
};
use rlmesh_session::{
    ChunkDraft, HostConfig, Participant, SessionError, SessionHost, Transport, TransportConfig, sdk,
};

const WAIT: Duration = Duration::from_secs(20);
const CART: &str = r#"{
    "wheel": {"kind": "joints", "count": 1, "fields": ["pos"], "hz": 50,
        "command": "velocity", "safe": "brake", "max_action_age_ms": 60000},
    "lift": {"kind": "joints", "count": 1, "fields": ["pos"], "hz": 50,
        "command": "velocity", "safe": "stop", "max_action_age_ms": 60000}}"#;

/// Asks `done` every few milliseconds until it is true.
async fn wait_until(what: &str, mut done: impl FnMut() -> bool) {
    let mut poll = tokio::time::interval(Duration::from_millis(5));
    let asked = async {
        while !done() {
            poll.tick().await;
        }
    };
    let waited = tokio::time::timeout(WAIT, asked).await;
    waited.unwrap_or_else(|_| panic!("timed out waiting for {what}"));
}

async fn host(
    transport: Transport,
    address: &SessionAddress,
    identity: Arc<HostIdentity>,
) -> SessionHost {
    let mut config = HostConfig::new(address.tenant.clone(), address.session);
    config.identity = identity;
    config.health_log = None;
    SessionHost::start(transport, config).await.expect("host")
}

struct Cart {
    host: SessionHost,
    identity: Arc<HostIdentity>,
    address: SessionAddress,
    slot: sdk::RobotSlot,
    controller: Participant,
}

impl Cart {
    /// A cart whose wheel was just given a velocity that holds for a minute.
    async fn driven() -> Self {
        let (transport, base) = open_local_listener("127.0.0.1".parse().expect("ip"))
            .await
            .expect("transport");
        let mut address = SessionAddress::new(base, "cart").expect("address");
        let identity = HostConfig::new(address.tenant.clone(), address.session).identity;
        address.key = Some(AddressKey::of(&identity));
        let host = host(transport, &address, identity.clone()).await;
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

    /// Arms, takes a lease on the wheel and sends it a velocity until `done`.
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
        wait_until("a velocity", || {
            let now = controller.session_now_ns();
            tx.send(ChunkDraft {
                based_on: vec![InputRange::one(ChannelId(99), 1)],
                t0_ns: now,
                dt_ns: 60_000_000_000,
                replace_from_ns: now,
                valid_until_ns: now + 60_000_000_000,
                actions: Bytes::from([3.0_f32.to_le_bytes(), [0; 4]].concat()),
                tick: 0,
            })
            .expect("send");
            done()
        })
        .await;
    }

    /// The robot rejoins while nothing ticks it: the host heard no heartbeat and dropped it.
    async fn dropped_and_back(&self) {
        let before = self.robot();
        before.participant().set_heartbeats_enabled(false);
        self.back(&before).await;
    }

    async fn back(&self, before: &Arc<Robot>) {
        let again = || !Arc::ptr_eq(&self.robot(), before);
        wait_until("the cart joined again", again).await;
    }

    /// An e-stop set and cleared between two ticks: it brakes, and stops the session.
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
