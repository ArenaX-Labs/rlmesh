use alloc::string::ToString;

use super::*;
use rlmesh_protocol::auth;
use rlmesh_protocol::crypto::Rng;
use rlmesh_protocol::wire::Member;
use rlmesh_protocol::wire::codec;
use rlmesh_protocol::wire::codec::MAX_VIEW_MEMBERS;

const PUBLISHES: &str =
    r#"{"eyes": {"kind": "joints", "names": ["pan"], "fields": ["pos"], "hz": 50}}"#;

fn robot() -> Box<Robot> {
    robot_with(PUBLISHES)
}

pub(super) fn robot_with(map: &str) -> Box<Robot> {
    let keypair = |b: u8| {
        let mut private = zeroize::Zeroizing::new([b; 32]);
        rlmesh_protocol::crypto::StaticKeypair::from_private(&mut private)
    };
    Robot::new(Config {
        tenant: TenantId::new("test").unwrap(),
        session: SessionId::named("default"),
        name: ParticipantId::new("eyes").unwrap(),
        credential: Credential::new(keypair(1), *keypair(2).public()),
        robot_json: String::from(map),
        heartbeat_ms: 50,
        homes: alloc::vec![(String::from("127.0.0.1"), 7447)],
    })
    .unwrap()
}

struct Counter(u8);

impl Rng for Counter {
    fn fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), rlmesh_protocol::crypto::RngError> {
        for b in dest {
            self.0 = self.0.wrapping_add(1);
            *b = self.0;
        }
        Ok(())
    }
}

#[test]
fn its_hello_carries_this_builds_wire_revision() {
    let mut robot = robot();
    robot.start(7, &mut Counter(0), 0);
    let key = robot.keys.handshake();
    let hello = robot
        .out
        .iter()
        .find_map(|action| match action {
            Action::Query {
                key: k,
                payload: Some(payload),
                ..
            } if *k == key => Some(codec::decode_handshake_request(payload).expect("hello")),
            _ => None,
        })
        .expect("a handshake query");
    assert_eq!(
        hello.wire_revision,
        rlmesh_protocol::wire::version::WIRE_REVISION
    );
}

fn attached() -> (Box<Robot>, rlmesh_protocol::auth::Candidate) {
    attached_with(PUBLISHES)
}

pub(super) fn attached_with(map: &str) -> (Box<Robot>, rlmesh_protocol::auth::Candidate) {
    use rlmesh_protocol::auth::{HostAuth, HostIdentity};
    let mut rng = Counter(0);
    let identity = HostIdentity::generate(&mut rng).expect("identity");
    let mut robot = robot_with(map);
    robot.config.credential = identity.local_credential();
    let session = robot.config.session.to_string();
    let mut auth = HostAuth::new(&identity, robot.config.tenant.as_str(), &session, 7);
    let (initiator, hello) = robot
        .config
        .credential
        .start(
            &mut rng,
            robot.config.tenant.as_str(),
            &session,
            7,
            &robot.config.name,
        )
        .expect("hello");
    let (msg2, host) = auth
        .handshake(
            &mut rng,
            &identity,
            &hello,
            &rlmesh_protocol::authority::Access::default(),
        )
        .expect("handshake");
    let attached = auth::finish(initiator, &msg2).expect("attached");
    robot.generation = attached.accept.generation;
    robot.link = Some(Link::new(robot.config.name.clone(), attached));
    robot.started = true;
    robot.phase = Phase::Running;
    (robot, host)
}

#[test]
fn a_view_it_cannot_take_is_dropped_and_the_one_held_kept() {
    let (mut robot, mut host) = attached();
    let key = robot.routes.sealed_view.clone();
    let mut seal = |body: &[u8]| {
        host.down
            .seal(rlmesh_protocol::crypto::Kind::DeviceView, &key, body)
            .expect("seal")
    };
    let good = DeviceView {
        revision: 3,
        generation: robot.generation,
        ..DeviceView::empty(robot.config.name.clone())
    };
    let mut msg = seal(&codec::encode_view(&good));
    robot.sample(SUB_VIEW_SEALED, &key, &mut msg, 1);
    assert_eq!(robot.view().map(|v| v.revision), Some(3));

    let mut head = alloc::vec![0x0a, 4];
    head.extend(b"eyes");
    head.extend([0x50, u8::try_from(robot.generation).expect("small")]);
    let with = |tail: &[u8]| [&head[..], tail].concat();
    let mut many = seal(&with(&[0x82, 0x01, 0x00].repeat(2000)));
    robot.sample(SUB_VIEW_SEALED, &key, &mut many, 2);
    let mut long = seal(&with(&[0x82, 0x01, 0xff, 0xff, 0xff, 0xff, 0x0f]));
    robot.sample(SUB_VIEW_SEALED, &key, &mut long, 3);
    let crowded = DeviceView {
        revision: 4,
        members: (0..=MAX_VIEW_MEMBERS)
            .map(|i| Member {
                id: ParticipantId::new(alloc::format!("p{i}")).expect("id"),
                generation: 1,
            })
            .collect(),
        ..good.clone()
    };
    let mut crowded = seal(&codec::encode_view(&crowded));
    robot.sample(SUB_VIEW_SEALED, &key, &mut crowded, 4);
    let mut huge = alloc::vec![0; MAX_RECEIVED + 1];
    robot.sample(SUB_VIEW_SEALED, &key, &mut huge, 5);

    assert_eq!(robot.dropped(Received::View, Dropped::TooLarge), 3);
    assert_eq!(robot.dropped(Received::View, Dropped::Malformed), 1);
    assert_eq!(robot.view_counts(), (1, 0, 4));
    assert_eq!(
        robot.view().map(|v| v.revision),
        Some(3),
        "the good one kept"
    );
    let _ = robot.poll(6);
    assert_eq!(robot.phase(), Phase::Running);
    let mut next = seal(&codec::encode_view(&DeviceView {
        revision: 5,
        ..good
    }));
    robot.sample(SUB_VIEW_SEALED, &key, &mut next, 7);
    assert_eq!(robot.view().map(|v| v.revision), Some(5));
}

#[test]
fn a_message_the_heap_has_no_room_for_is_dropped_and_the_next_taken() {
    let (mut robot, mut host) = attached();
    let key = robot.routes.sealed_view.clone();
    let view = DeviceView {
        revision: 3,
        generation: robot.generation,
        ..DeviceView::empty(robot.config.name.clone())
    };
    let sealed = host
        .down
        .seal(
            rlmesh_protocol::crypto::Kind::DeviceView,
            &key,
            &codec::encode_view(&view),
        )
        .expect("seal");
    crate::heap::without_room(|| {
        robot.sample(SUB_VIEW_SEALED, &key, &mut sealed.clone(), 1);
        robot.reply(1, b"reply", 1, &mut Counter(0));
        robot.datagram(&[0; 16], 1);
    });
    assert_eq!(robot.view().map(|v| v.revision), None);
    assert_eq!(robot.dropped(Received::View, Dropped::NoMemory), 1);
    assert_eq!(robot.dropped(Received::Reply, Dropped::NoMemory), 1);
    robot.sample(SUB_VIEW_SEALED, &key, &mut sealed.clone(), 2);
    assert_eq!(robot.view().map(|v| v.revision), Some(3));
    assert_eq!(robot.phase(), Phase::Running);
}

#[test]
fn a_host_that_never_answers_never_grows_the_ctl_queue() {
    let mut robot = robot();
    for i in 0..10_000_u32 {
        robot.enqueue(Command::EnterSafe {
            reason: alloc::format!("fall {i}"),
            code: ReasonCode::Unspecified,
        });
        robot.enqueue(Command::GetKeys);
        robot.enqueue(Command::DemandAck {
            channel: ChannelId(i % 100),
            revision: u64::from(i),
        });
    }
    assert!(
        robot.queue.len() <= CTL_QUEUE_MAX,
        "{} queued",
        robot.queue.len()
    );
    assert!(
        robot
            .queue
            .iter()
            .any(|c| matches!(c, Command::EnterSafe { reason, .. } if reason == "fall 9999"))
    );
    assert_eq!(
        robot
            .queue
            .iter()
            .filter(|c| matches!(c, Command::EnterSafe { .. }))
            .count(),
        1
    );
}
