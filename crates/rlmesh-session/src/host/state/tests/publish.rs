use super::*;
use crate::wire::AuthorityView;
use crate::wire::version::{VIEW_DEVICE_LEAN, VIEW_DEVICE_SEALED};

const BOARD_STATE: usize = 4096 - 512;
const QUARTER: i64 = GRACE / 4;

/// A host whose state carries a binding table of `len` bytes, and its answer to a state query.
fn state_reply(len: usize) -> (Host, QueryId, Vec<Output>) {
    let (mut host, _) = Host::new();
    let mut controller = host.attach(T0, "controller", Role::Controller);
    let declare = Command::DeclareBinding {
        fingerprint: Fingerprint::from(7),
        revision: 0,
        table_json: format!(r#"{{"note": "{}"}}"#, "x".repeat(len)),
        channels: Vec::new(),
        replan_hz: 0.0,
        contracts: Vec::new(),
        grids: Vec::new(),
    };
    host.call(T0, &mut controller, 2, declare)
        .result
        .expect("bound");
    let query = host.query();
    let outputs = host.step(T0 + MS, Input::StateQuery { query });
    (host, query, outputs)
}

#[test]
fn a_state_that_fits_a_board_message_is_one_reply_and_a_larger_one_is_followed_by_its_header() {
    let (_, query, outputs) = state_reply(2000);
    let probe = reply_to(&outputs, query).expect("one reply").len();
    let fits = 2000 + BOARD_STATE - probe;

    let (_, query, outputs) = state_reply(fits);
    assert_eq!(labels(&outputs), [format!("reply {}", query.0)]);
    assert_eq!(
        reply_to(&outputs, query).expect("a reply").len(),
        BOARD_STATE
    );

    let (host, query, outputs) = state_reply(fits + 1);
    assert_eq!(labels(&outputs), [format!("state reply {}", query.0)]);
    let Some(Output::StateReply { state, header, .. }) = outputs.first() else {
        panic!("{outputs:?}");
    };
    assert_eq!(state.len(), BOARD_STATE + 1);
    let state = signed::peek(state).expect("signed");
    let decoded = codec::decode_state(state.body).expect("the whole state");
    assert_eq!(decoded.bindings.len(), 1);
    let header = header.as_ref().expect("a header");
    let header = signed::peek(header).expect("signed");
    assert!(header.body.is_empty());
    assert_eq!(header.header.kind, signed::SignedKind::AuthorityState);
    assert_eq!(header.header.host_instance, host.instance);
    assert!(header.header.seq > state.header.seq);
}

fn views(outputs: &[Output], robot: &ParticipantId) -> usize {
    published(outputs, &Topic::HostView(robot.clone())).len()
}

#[test]
fn a_robots_view_goes_out_on_a_change_and_a_renewal_waits_a_quarter_of_the_lease_grace() {
    let (host, robot, controller, arm, binding) = armed_on(Host::new().0, &[VIEW_DEVICE], ARM);
    let (mut host, mut robot, mut controller) = granted(host, robot, controller, arm, binding);
    host.heartbeat(T0 + 10 * MS, &controller);

    let renewal = [(QUARTER - 1, 0), (QUARTER, 1)];
    let mut last = Vec::new();
    for (after, sent) in renewal {
        let outputs = host.step(T0 + after, Input::Republish);
        assert!(state_published(&outputs));
        assert_eq!(
            views(&outputs, &robot.id),
            sent,
            "{after} ns after the last view"
        );
        last = outputs;
    }
    let key = host.state.keys.host_view(&robot.id);
    let view = robot
        .link
        .open_view(
            &key,
            published(&last, &Topic::HostView(robot.id.clone()))[0],
        )
        .expect("signed for the robot");
    assert_eq!(
        view.lease(arm).map(|l| l.expires_ns),
        Some(T0 + 10 * MS + GRACE)
    );

    let (_, outputs) = host.call_with(T0 + QUARTER + MS, &mut controller, 5, Command::Disarm);
    assert_eq!(views(&outputs, &robot.id), 1, "a change goes out at once");
    let outputs = host.step(T0 + 10 * QUARTER, Input::Republish);
    assert_eq!(
        views(&outputs, &robot.id),
        0,
        "an unchanged view never again"
    );
}

#[test]
fn a_held_lease_reaches_its_robots_view_every_quarter_of_the_lease_grace() {
    let (host, robot, controller, arm, binding) = armed_on(Host::new().0, &[VIEW_DEVICE], ARM);
    let (mut host, robot, controller) = granted(host, robot, controller, arm, binding);
    let mut sent = Vec::new();
    let mut now = T0;
    while now < T0 + 300 * MS {
        now += TICK;
        host.heartbeat(now, &controller);
        if views(&host.tick(now), &robot.id) > 0 {
            sent.push((now - T0) / MS);
        }
    }
    assert_eq!(sent, [70, 140, 210, 280]);
}

#[test]
fn an_idle_robots_view_goes_out_each_quarter_as_its_clock_estimate_ages() {
    let (mut host, _) = Host::new();
    let robot = host.robot(T0, "robot", &[VIEW_DEVICE], ARM);
    let mut beat = host.beat(T0, &robot);
    beat.seq = 2;
    beat.previous = Some(crate::wire::TimingSample {
        seq: 1,
        t1_ns: T0 - 4 * MS,
        t2_ns: T0 - 3 * MS,
        t3_ns: T0 - 2 * MS,
        t4_ns: T0 - MS,
    });
    host.step(
        T0,
        Input::Heartbeat {
            from: robot.id.clone(),
            heartbeat: beat,
            t2_ns: T0,
        },
    );
    let first = host.step(T0, Input::Republish);
    assert_eq!(
        views(&first, &robot.id),
        1,
        "the robot's clock mapping is a change"
    );
    let mut sent = Vec::new();
    let mut now = T0;
    while now < T0 + 300 * MS {
        now += TICK;
        if views(&host.step(now, Input::Republish), &robot.id) > 0 {
            sent.push((now - T0) / MS);
        }
    }
    assert_eq!(sent, [70, 140, 210, 280]);
}

#[test]
fn a_view_is_sealed_when_both_sides_list_it_and_signed_otherwise() {
    let both = &[VIEW_DEVICE, VIEW_DEVICE_SEALED][..];
    let cases = [
        ("both list sealed views", true, both, true),
        ("the robot does not", true, &[VIEW_DEVICE][..], false),
        ("the host does not", false, both, false),
    ];
    for (case, host_seals, supports, sealed) in cases {
        let host = Host::configured(|c| {
            c.supports.retain(|f| host_seals || f != VIEW_DEVICE_SEALED);
        });
        let (mut host, mut robot, mut controller, _, _) = armed_on(host, supports, ARM);
        let armed = DeviceView::of(&host.state.authority.snapshot(Vec::new(), 0), &robot.id);
        let (_, outputs) = host.call_with(T0 + MS, &mut controller, 4, Command::Disarm);
        let topic = if sealed {
            Topic::ParticipantView(robot.id.clone())
        } else {
            Topic::HostView(robot.id.clone())
        };
        let sent = published(&outputs, &topic);
        assert_eq!(sent.len(), 1, "{case}: {:?}", labels(&outputs));
        let view = if sealed {
            let key = host.state.keys.participant_view(&robot.id);
            let (mut view, mut msg) = (armed, sent[0].to_vec());
            let opened = robot.link.open_sealed_view_into(&key, &mut msg, &mut view);
            opened.map(|()| view)
        } else {
            let key = host.state.keys.host_view(&robot.id);
            robot.link.open_view(&key, sent[0])
        };
        assert_eq!(view.expect(case).mode, Mode::Disarmed, "{case}");
    }
}

#[test]
fn an_unsent_view_goes_out_in_the_same_form_at_the_next_publish() {
    let both = &[VIEW_DEVICE, VIEW_DEVICE_SEALED][..];
    let cases = [
        ("sealed", both, false, [1, 0]),
        ("signed", &[VIEW_DEVICE][..], false, [0, 1]),
        ("delivered", both, true, [0, 0]),
    ];
    for (case, supports, delivered, next) in cases {
        let (mut host, _) = Host::new();
        let robot = host.robot(T0, "robot", supports, ARM);
        if !delivered {
            host.state.view_unsent(&robot.id);
        }
        let outputs = host.step(T0 + MS, Input::Republish);
        let sent = [
            Topic::ParticipantView(robot.id.clone()),
            Topic::HostView(robot.id.clone()),
        ]
        .map(|topic| published(&outputs, &topic).len());
        assert_eq!(sent, next, "{case}");
    }
}

#[test]
fn a_view_query_is_answered_only_for_a_robot_that_asks_for_views() {
    let (mut host, _) = Host::new();
    let mut robot = host.robot(T0, "robot", &[VIEW_DEVICE], ARM);
    let twin = host.robot(T0, "twin", &[], ARM);
    let keys = host.state.keys.clone();
    let cases = [
        ("a robot that asks", keys.host_view(&robot.id), true),
        ("a robot that does not", keys.host_view(&twin.id), false),
        ("no robot's", "nowhere".to_string(), false),
    ];
    for (case, key, answered) in cases {
        let query = host.query();
        let outputs = host.step(
            T0 + MS,
            Input::ViewQuery {
                query,
                key: key.clone(),
            },
        );
        if !answered {
            assert_eq!(labels(&outputs), [format!("discard {}", query.0)], "{case}");
            continue;
        }
        assert_eq!(labels(&outputs), [format!("reply {}", query.0)], "{case}");
        let view = robot
            .link
            .open_view(&key, reply_to(&outputs, query).expect("a reply"))
            .expect("signed for the robot");
        assert_eq!(
            (view.robot, view.parts.len()),
            (robot.id.clone(), 1),
            "{case}"
        );
    }
}

#[test]
fn a_robot_that_asks_for_views_is_answered_with_its_view_and_a_lean_one_gets_parts_only_in_replies()
{
    let cases = [
        ("full", &[VIEW_DEVICE][..], 1),
        ("lean", &[VIEW_DEVICE, VIEW_DEVICE_LEAN][..], 0),
    ];
    for (case, supports, published_parts) in cases {
        let (mut host, _) = Host::new();
        let (mut board, _) = host.handshake(T0, "board");
        let attached = host.call_view(
            T0,
            &mut board,
            1,
            attach_supporting("board", Role::Embodiment, supports),
        );
        attached.result.expect("attached");
        assert_eq!(
            attached.view.map(|v| v.robot),
            Some(board.id.clone()),
            "{case}"
        );
        let declare = Command::DeclareParts {
            spec_version: SPEC_VERSION,
            robot_json: ARM.into(),
            seal: Vec::new(),
        };
        let sealed = board.seal(2, &declare);
        let (query, outputs) = host.send(T0, sealed);
        let declared = board.open_view(&outputs, query, 2).expect("a view answer");
        let view = declared.view.expect("its view");
        assert_eq!(
            view.parts.len(),
            1,
            "{case}: a declare's reply carries its parts"
        );
        assert_eq!(view.parts[0].owner, board.id, "{case}");
        let mut outputs = outputs;
        outputs.extend(host.step(T0 + QUARTER, Input::Republish));
        let key = host.state.keys.host_view(&board.id);
        let sent = published(&outputs, &Topic::HostView(board.id.clone()));
        assert_eq!(sent.len(), 1, "{case}: {:?}", labels(&outputs));
        let view = board.link.open_view(&key, sent[0]).expect("signed");
        assert_eq!(view.parts.len(), published_parts, "{case}");

        let sealed = board.seal(3, &Command::GetKeys);
        let (query, outputs) = host.send(T0, sealed);
        let mut reply = reply_to(&outputs, query).expect("a reply").to_vec();
        assert!(
            board.link.reply(&board.ctl, &mut reply, 3, 0).is_err(),
            "{case}: no state for a full decoder"
        );
    }
}
