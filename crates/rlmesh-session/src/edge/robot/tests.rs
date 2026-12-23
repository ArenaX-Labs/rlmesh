use std::time::Duration;

use super::Robot;
use crate::address::{AddressKey, SessionAddress};
use crate::controller::{Controller, ControllerConfig};
use crate::edge::EdgeConfig;
use crate::spec::{ControllerSpec, RunOptions};
use crate::wire::{EdgeMode, PriorityClass, Role};

const WAIT: Duration = Duration::from_secs(20);
const ARM: &str = r#"{
    "arm": {"kind": "joints", "names": ["a", "b"], "fields": ["pos"], "hz": 100,
            "command": "position", "safe": "stop", "hold_max_ms": 1000}
}"#;
const SPEC: &str = r#"{
    "hz": 50,
    "actions": {"arm": {"kind": "joints", "at": "cart:arm", "command": "position", "hz": 100}}
}"#;

async fn until(what: &str, mut done: impl FnMut() -> bool) {
    let mut look = tokio::time::interval(Duration::from_millis(5));
    let waits = async {
        while !done() {
            look.tick().await;
        }
    };
    tokio::time::timeout(WAIT, waits).await.expect(what);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_robot_whose_computer_was_suspended_is_held_until_it_is_re_armed() {
    let ip = "127.0.0.1".parse().expect("ip");
    let (transport, base) = crate::transport::open_local_listener(ip)
        .await
        .expect("transport");
    let mut address = SessionAddress::new(base, "lid").expect("address");
    let config = crate::HostConfig::new(address.tenant.clone(), address.session);
    address.key = Some(AddressKey::of(&config.identity));
    let host = crate::SessionHost::start(transport, config)
        .await
        .expect("host");
    let join = async |name: &str, role: Role, priority: PriorityClass| {
        let joined = address.join_with(name, vec![role], priority, WAIT, |_| {});
        joined.await.expect("joined")
    };
    let cart = join("cart", Role::Embodiment, PriorityClass::Scripted).await;
    let robot = Robot::declare(cart, ARM, EdgeConfig::default())
        .await
        .expect("declared");
    robot.participant().arm().await.expect("armed");
    let model = join("model", Role::Controller, PriorityClass::Model).await;
    let model = Controller::bind(
        model.into(),
        &ControllerSpec::parse(SPEC).expect("spec"),
        &RunOptions::named("model"),
        ControllerConfig::default(),
    )
    .await
    .expect("bound");
    model.want_leases();
    until("the model holding the arm", || model.holds()).await;

    robot.suspend();
    let woken = robot.due("arm").expect("open");
    assert!(woken.is_some_and(|due| due.mode == EdgeMode::Safe));
    until("the host holding the robot", || {
        let _ = robot.due("arm");
        !host.snapshot().held.is_empty()
    })
    .await;
    let snapshot = host.snapshot();
    assert!(snapshot.leases.is_empty(), "{:?}", snapshot.leases);
    let says = snapshot
        .held_refusal(&snapshot.held[0].robot)
        .expect("held");
    assert!(
        says.contains("its computer was suspended") && says.contains("robot.rearm(\"cart\")"),
        "{says}"
    );

    until("the model hearing of it", || !model.holds()).await;
    let cart = robot.participant().id().clone();
    robot.participant().rearm(&cart).await.expect("re-armed");
    until("the model holding it again", || model.holds()).await;
}
