use super::*;
use crate::address::{AddressKey, SessionAddress};
use crate::auth::Device;
use crate::wire::PriorityClass;
use crate::{HostConfig, SessionHost};

const WAIT: Duration = Duration::from_secs(20);

/// A session that also knows `devices`, and its address.
async fn session(devices: Vec<Device>) -> (SessionHost, SessionAddress) {
    let (transport, base) = crate::transport::open_local_listener("127.0.0.1".parse().expect("ip"))
        .await
        .expect("transport");
    let mut address = SessionAddress::new(base, "cart").expect("address");
    let mut config = HostConfig::new(address.tenant.clone(), address.session);
    config.health_log = None;
    config.devices = devices;
    address.key = Some(AddressKey::of(&config.identity));
    let host = SessionHost::start(transport, config).await.expect("host");
    (host, address)
}

async fn cart(address: &SessionAddress) -> Result<Participant, SessionError> {
    let (roles, priority) = (vec![Role::Embodiment], PriorityClass::Scripted);
    address
        .join_with("cart", roles, priority, WAIT, |_| {})
        .await
}

#[tokio::test(flavor = "multi_thread")]
async fn a_recorded_state_of_an_earlier_holder_takes_no_name_and_a_later_one_does() {
    let (_host, address) = session(Vec::new()).await;
    let stranger = Transport::open(&crate::TransportConfig::per_class_tcp(address.base))
        .await
        .expect("a client without a key");
    let mut held = Vec::new();
    let mut config = None;
    for _ in 0..3 {
        let robot = cart(&address).await.expect("the name is free");
        let key = robot.keys().host_state();
        let state = ask(stranger.control(), &key, None, WAIT).await;
        held.push((robot.seat().expect("attached"), state.expect("a state")));
        config.get_or_insert_with(|| {
            let id = robot.id().clone();
            let (tenant, session) = (address.tenant.clone(), address.session);
            let (roles, priority) = (vec![Role::Embodiment], PriorityClass::Scripted);
            let mut config = ParticipantConfig::new(tenant, session, id, roles, priority);
            config.credential = address.credential().ok();
            config
        });
        robot.close().await;
    }
    let [(earlier, replayed), (mine, own), (taker, taken)] = &held[..] else {
        panic!("three holders")
    };
    let config = config.expect("a config");
    let keys = SessionKeys::new(&config.tenant, config.session);
    let key = keys.host_state();
    let mut unanswered = *taker;
    unanswered.1 += 1;
    for (seat, state, gives_up) in [
        (earlier, replayed, false),
        (mine, own, false),
        (taker, taken, true),
    ] {
        let mut attached = handshake_with(stranger.control(), &keys, &config, mine.0)
            .await
            .expect("a fresh handshake");
        let found = seat_in(&mut attached, &key, state, &config.id).expect("it verifies");
        assert_eq!(found, *seat);
        assert_eq!(taken_by(&[*mine], found), gives_up, "{found:?}");
        assert_eq!(taken_by(&[*mine, unanswered], found), gives_up, "{found:?}");
    }
    let restarted = (mine.0.wrapping_add(1), 1);
    assert!(taken_by(&[*mine], restarted));
    assert!(!taken_by(&[*mine, restarted], restarted));
}
