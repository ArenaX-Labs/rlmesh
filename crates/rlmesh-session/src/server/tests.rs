use std::net::{IpAddr, Ipv4Addr};

use super::*;
use crate::address::{AddressKey, SessionAddress};
use crate::sdk;
use crate::transport::open_local_listener;
use crate::wire::{Fingerprint, ParticipantId, PriorityClass, Role, SessionKeys, TenantId};

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_late_delete_of_a_rejoined_members_old_token_keeps_it_beside_others() {
    let (transport, _) = open_local_listener(IpAddr::from(Ipv4Addr::LOCALHOST))
        .await
        .expect("transport");
    let control = transport.control();
    let (a, b) = ("rlmesh/test/members/a", "rlmesh/test/members/b");
    let token = control.liveliness().declare_token(a).await.expect("token");
    let mut members: HashSet<String> = [a.to_string(), b.to_string()].into();
    assert!(!member_left(&mut members, a, control).await);
    assert!(members.contains(a), "a rejoined member stays tracked");
    assert!(member_left(&mut members, b, control).await);
    assert_eq!(members, HashSet::from([a.to_string()]));
    token.undeclare().await.expect("undeclare");
    assert!(member_left(&mut members, a, control).await);
    assert!(members.is_empty(), "{members:?}");
    transport.close().await.expect("close");
}

#[test]
fn a_change_is_a_member_of_the_tenant_joining_or_leaving_its_session() {
    let session = SessionId::new();
    let arm = format!("rlmesh/v2/cell/s/{session}/p/arm");
    let recorder = format!("rlmesh/v2/cell/s/{session}/p/{RECORDER}");
    for (key, tenant, recording, member) in [
        (&arm, "cell", true, true),
        (&arm, "other", false, false),
        (&recorder, "cell", false, true),
        (&recorder, "cell", true, false),
    ] {
        let change = member.then(|| (true, session, key.clone()));
        assert_eq!(member_change(true, key, tenant, recording), change, "{key}");
    }
    assert_eq!(
        member_change(true, "rlmesh/v2/cell/server", "cell", true),
        None
    );
}

#[tokio::test]
async fn only_a_later_arrival_in_its_own_session_counts_as_joining_it() {
    let (changed, arriving) = mpsc::unbounded_channel();
    let mut changes = Changes {
        arriving,
        queued: VecDeque::new(),
    };
    let (arm, other) = (SessionId::new(), SessionId::new());
    let sent = [
        (true, arm, "one"),
        (false, arm, "one"),
        (true, other, "three"),
        (false, arm, "zero"),
        (true, arm, "two"),
        (false, arm, "two"),
    ]
    .map(|(joined, session, key)| (joined, session, key.to_string()));
    for change in &sent {
        changed.send(change.clone()).expect("sent");
    }
    drop(changed);
    let mut taken = Vec::new();
    let mut arrivals = Vec::new();
    while let Some(change) = changes.next().await {
        taken.push(change);
        arrivals.push(changes.arrival_queued(arm));
    }
    assert_eq!(taken, sent, "looking ahead changes no order");
    assert_eq!(arrivals, [true, true, true, true, false, false]);
}

struct Tokens(
    zenoh::pubsub::Subscriber<zenoh::handlers::FifoChannelHandler<zenoh::sample::Sample>>,
);

impl Tokens {
    async fn of(control: &zenoh::Session, tenant: &TenantId) -> Self {
        let tokens = control
            .liveliness()
            .declare_subscriber(format!("rlmesh/v2/{tenant}/s/**"))
            .history(true);
        Self(tokens.await.expect("subscriber"))
    }

    async fn until(&self, wanted: &[(SampleKind, &str)], never: &str) {
        let mut wanted = wanted.to_vec();
        while !wanted.is_empty() {
            let sample =
                tokio::time::timeout(std::time::Duration::from_secs(20), self.0.recv_async());
            let sample = sample.await.expect("in time").expect("a token");
            let seen = (sample.kind(), sample.key_expr().as_str());
            assert!(seen != (SampleKind::Delete, never), "{never} is gone");
            wanted.retain(|wanted| *wanted != seen);
        }
    }
}

async fn token(control: &zenoh::Session, key: &str) -> zenoh::liveliness::LivelinessToken {
    control
        .liveliness()
        .declare_token(key.to_string())
        .await
        .expect("token")
}

fn participant(keys: &SessionKeys, name: &str) -> String {
    keys.participant(&ParticipantId::new(name).expect("id"))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_session_goes_on_when_someone_joins_behind_the_last_one_to_leave() {
    let (transport, _) = open_local_listener(IpAddr::from(Ipv4Addr::LOCALHOST))
        .await
        .expect("transport");
    let tenant = TenantId::new("joiner").expect("tenant");
    let session = SessionId::new();
    let keys = SessionKeys::new(&tenant, session);
    let host = keys.host_liveliness();
    let server = SessionServer::start(transport.clone(), HostConfig::new(tenant.clone(), session))
        .await
        .expect("server");
    let control = transport.control();
    let tokens = Tokens::of(control, &tenant).await;
    tokens.until(&[(SampleKind::Put, &host)], &host).await;

    let held = server.hosts.lock().await;
    let one = token(control, &participant(&keys, "one")).await;
    one.undeclare().await.expect("undeclare");
    let two = token(control, &participant(&keys, "two")).await;
    let last = SessionKeys::new(&tenant, SessionId::new());
    let marker = participant(&last, "marker");
    let _marker = token(control, &marker).await;
    tokens.until(&[(SampleKind::Put, &marker)], &host).await;
    drop(held);
    let applied = last.host_liveliness();
    tokens.until(&[(SampleKind::Put, &applied)], &host).await;

    server.stop_unclaimed_after(std::time::Duration::ZERO);
    tokens.until(&[(SampleKind::Delete, &host)], "").await;
    drop(two);
    server.shutdown().await;
    transport.close().await.expect("close");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_session_that_goes_on_still_names_the_robot_that_vanished_from_it() {
    const WAIT: std::time::Duration = std::time::Duration::from_secs(20);
    const CART: &str = r#"{"wheel": {"kind": "joints", "count": 1, "fields": ["pos"], "hz": 50,
        "command": "velocity", "safe": "brake"}}"#;
    let (transport, base) = open_local_listener(IpAddr::from(Ipv4Addr::LOCALHOST))
        .await
        .expect("transport");
    let mut address = SessionAddress::new(base, "cart").expect("address");
    let config = HostConfig::new(address.tenant.clone(), address.session);
    address.key = Some(AddressKey::of(&config.identity));
    let keys = SessionKeys::new(&address.tenant, address.session);
    let host = keys.host_liveliness();
    let server = SessionServer::start(transport.clone(), config).await;
    let server = server.expect("server");
    let control = transport.control();
    let tokens = Tokens::of(control, &address.tenant).await;
    let operator = |name: &'static str| {
        let (roles, priority) = (vec![Role::Controller], PriorityClass::Operator);
        address.join_with(name, roles, priority, WAIT, |_| {})
    };

    let robot = sdk::connect_robot(&address, "cart", CART, WAIT).await;
    let robot = robot.expect("robot");
    let first = operator("first").await.expect("operator");
    let wheel = robot.part("wheel").expect("a part").channel;
    let binding = Fingerprint::from(1);
    let bound = first.declare_binding(binding, "{}", vec![wheel], 0.0).await;
    bound.expect("bind");
    first.arm().await.expect("arm");
    let cart = robot.participant().id().clone();
    first.rearm(&cart).await.expect("rearm");
    first.grant_lease(wheel, None).await.expect("lease");

    let held = server.hosts.lock().await;
    drop(robot);
    first.close().await;
    let left = ["cart", "first"].map(|name| participant(&keys, name));
    let left = left
        .each_ref()
        .map(|key| (SampleKind::Delete, key.as_str()));
    tokens.until(&left, &host).await;
    let late = operator("late").await.expect("the session is still there");
    let last = SessionKeys::new(&address.tenant, SessionId::new());
    let _marker = token(control, &participant(&last, "marker")).await;
    drop(held);
    let applied = last.host_liveliness();
    tokens.until(&[(SampleKind::Put, &applied)], &host).await;

    let told = late.estop("x").await.expect_err("nobody answers for it");
    let told = told.to_string();
    assert!(told.contains("cart (wheel; unreachable for"), "{told}");
    server.shutdown().await;
    transport.close().await.expect("close");
}

#[cfg(feature = "record")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_session_someone_joins_while_its_recording_is_finished_goes_on_in_a_new_file() {
    let (transport, _) = open_local_listener(IpAddr::from(Ipv4Addr::LOCALHOST))
        .await
        .expect("transport");
    let tenant = TenantId::new("recorded").expect("tenant");
    let session = SessionId::new();
    let keys = SessionKeys::new(&tenant, session);
    let (host, recorder) = (keys.host_liveliness(), participant(&keys, RECORDER));
    let dir = tempfile::tempdir().expect("tempdir");
    let mut rolling = Rolling::new(dir.path());
    rolling.min_free_bytes = 0;
    let config = HostConfig::new(tenant.clone(), session);
    let server = SessionServer::start_recording(transport.clone(), config, rolling)
        .await
        .expect("server");
    let control = transport.control();
    let tokens = Tokens::of(control, &tenant).await;
    tokens.until(&[(SampleKind::Put, &recorder)], &host).await;

    let (finish, finishing) = tokio::sync::oneshot::channel::<()>();
    let mut recorders = server.recorders.lock().await;
    let recording = recorders.remove(&session).expect("recorded");
    recorders.insert(
        session,
        tokio::spawn(async move {
            let _ = finishing.await;
            recording.await.expect("recorder")
        }),
    );
    drop(recorders);
    let one = token(control, &participant(&keys, "one")).await;
    one.undeclare().await.expect("undeclare");
    while server.recorders.lock().await.contains_key(&session) {
        tokio::task::yield_now().await;
    }
    let joined = participant(&keys, "two");
    let two = token(control, &joined).await;
    tokens.until(&[(SampleKind::Put, &joined)], &host).await;
    finish.send(()).expect("finishing");
    let changed = [
        (SampleKind::Delete, &*recorder),
        (SampleKind::Put, &recorder),
    ];
    for change in changed {
        tokens.until(&[change], &host).await;
    }

    two.undeclare().await.expect("undeclare");
    tokens.until(&[(SampleKind::Delete, &host)], "").await;
    server.shutdown().await;
    transport.close().await.expect("close");
    let files = std::fs::read_dir(dir.path().join("rolling").join(session.to_string()));
    assert_eq!(files.expect("a recording").count(), 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_token_alone_keeps_no_session_and_sessions_stop_at_the_limit() {
    let (transport, _) = open_local_listener(IpAddr::from(Ipv4Addr::LOCALHOST))
        .await
        .expect("transport");
    let tenant = TenantId::new("limits").expect("tenant");
    let config = HostConfig::new(tenant.clone(), SessionId::new());
    let server = SessionServer::start(transport.clone(), config)
        .await
        .expect("server");
    server.stop_unclaimed_after(std::time::Duration::from_millis(300));
    let token = |session: SessionId| {
        let control = transport.control().clone();
        let key = format!("rlmesh/v2/{tenant}/s/{session}/p/stranger");
        async move {
            control
                .liveliness()
                .declare_token(key)
                .await
                .expect("token")
        }
    };
    let wait_for = |want: usize| {
        let server = &server;
        async move {
            for _ in 0..200 {
                if server.sessions().await.len() == want {
                    return true;
                }
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
            false
        }
    };
    let stranger = SessionId::new();
    let _token = token(stranger).await;
    assert!(wait_for(2).await, "a token starts its session");
    assert!(wait_for(1).await, "no participant attached: it stops");

    server.limit_sessions(1);
    let _other = token(SessionId::new()).await;
    tokio::time::sleep(std::time::Duration::from_millis(300)).await;
    assert_eq!(
        server.sessions().await.len(),
        1,
        "at the limit, none starts"
    );
    server.shutdown().await;
    let _late = token(SessionId::new()).await;
    let started = tokio::time::timeout(std::time::Duration::from_millis(300), wait_for(1));
    assert!(started.await.is_err(), "none starts once it is shut down");
    transport.close().await.expect("close");
}
