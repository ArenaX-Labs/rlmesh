use super::*;
use crate::address::{AddressKey, SessionAddress};
use crate::auth::{Credential, Device};
use crate::authority::DeviceAccess;
use crate::crypto::StaticKeypair;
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

#[tokio::test(flavor = "multi_thread")]
async fn a_name_another_device_has_is_refused_and_said_once() {
    let theirs = StaticKeypair::generate(&mut OsRng).expect("key");
    let device = Device {
        id: "other".into(),
        public: *theirs.public(),
        access: DeviceAccess::new(Some(PriorityClass::Scripted)),
    };
    let (host, address) = session(vec![device]).await;
    let mut as_other = address.clone();
    as_other.credential = Some(Credential::new(theirs, *host.credential().host_static()));
    let other = cart(&as_other).await.expect("the name is free");

    let present = cart(&address).await.err().expect("someone is there");
    other.close().await;
    let bound = cart(&address).await.err().expect("another device's name");
    let unrelated = SessionError::NoReply(WAIT);
    let mut refusals = NameRefusals::default();
    let said = [
        &present, &unrelated, &bound, &unrelated, &bound, &unrelated, &present,
    ]
    .map(|err| refusals.say(err));
    assert_eq!(
        said,
        [false, false, false, false, true, false, false],
        "{present}; {bound}"
    );
}

async fn stand_in_that_answers_all_but_the_attach(
    address: &SessionAddress,
) -> (Vec<Box<dyn Send>>, SessionAddress) {
    let real = Transport::open(&crate::TransportConfig::per_class_tcp(address.base))
        .await
        .expect("a link to the host");
    let (transport, base) = crate::transport::open_local_listener("127.0.0.1".parse().expect("ip"))
        .await
        .expect("transport");
    let keys = SessionKeys::new(&address.tenant, address.session);
    let mut declared: Vec<Box<dyn Send>> = Vec::new();
    for key in [keys.host_state(), keys.handshake()] {
        let real = real.clone();
        let queryable = transport
            .control()
            .declare_queryable(key.clone())
            .callback(move |query| {
                let (real, key) = (real.clone(), key.clone());
                tokio::spawn(async move {
                    let asked = query.payload().map(|p| p.to_bytes().into_owned());
                    let answer = ask(real.control(), &key, asked, WAIT).await;
                    let _ = query.reply(&key, answer.expect("the host answers")).await;
                });
            })
            .await
            .expect("queryable");
        declared.push(Box::new(queryable));
    }
    let token = transport
        .control()
        .liveliness()
        .declare_token(keys.host_liveliness())
        .await
        .expect("token");
    declared.push(Box::new((token, transport, real)));
    let mut address = address.clone();
    address.base = base;
    (declared, address)
}

#[tokio::test(flavor = "multi_thread")]
async fn joining_a_session_that_ends_says_so_and_waits_for_nobody() {
    let (_host, address) = session(Vec::new()).await;
    let (_gone, address) = stand_in_that_answers_all_but_the_attach(&address).await;
    let err = cart(&address).await.err().expect("nobody attaches it");
    assert!(matches!(err, SessionError::Ended(_)), "{err}");
}
