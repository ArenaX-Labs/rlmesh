use super::*;
use crate::wire::{DataPath, Epoch, ParticipantReport, TimingSample};

fn rows(outputs: Vec<Output>) -> Vec<ParticipantHealth> {
    match <[Output; 1]>::try_from(outputs) {
        Ok([Output::Health(rows)]) => rows,
        Ok(other) => panic!("{other:?}"),
        Err(outputs) => panic!("{:?}", labels(&outputs)),
    }
}

#[test]
fn a_heartbeat_fills_its_links_health_row_and_one_from_a_stranger_is_ignored() {
    let (mut host, _) = Host::new();
    let robot = host.robot(T0, "robot", &[], ARM);
    let _controller = host.attach(T0, "controller", Role::Controller);
    let arm = host.state.snapshot().parts[0].channel;
    let (stranger, _) = host.handshake(T0, "stranger");
    let mut beat = host.beat(T0 + MS, &robot);
    beat.seq = 2;
    beat.previous = Some(TimingSample {
        seq: 1,
        t1_ns: T0 - 4 * MS,
        t2_ns: T0 - 3 * MS,
        t3_ns: T0 - 2 * MS,
        t4_ns: T0 - MS,
    });
    beat.queue_depth = 3;
    beat.last_seq_seen = vec![(arm, 41)];
    beat.last_chunk_accepted = 7;
    beat.last_chunk_applied = 6;
    beat.chunks_accepted = 9;
    beat.rejected = vec![(Rejection::NoLease, 2)];
    for (from, heartbeat) in [
        (robot.id.clone(), beat),
        (stranger.id.clone(), host.beat(T0 + MS, &stranger)),
    ] {
        let outputs = host.step(
            T0 + MS,
            Input::Heartbeat {
                from,
                heartbeat,
                t2_ns: T0 + MS,
            },
        );
        assert!(outputs.is_empty(), "{:?}", labels(&outputs));
    }

    let rows = rows(host.step(T0 + 2 * MS, Input::Health));
    let ids: Vec<&str> = rows.iter().map(|r| r.participant.as_str()).collect();
    assert_eq!(ids, ["controller", "robot"]);
    let (controller, robot) = (&rows[0], &rows[1]);
    assert_eq!(
        (controller.heartbeats, controller.data_path),
        (0, DataPath::Unknown)
    );
    assert_eq!(robot.heartbeats, 1);
    assert_eq!(robot.rtt_ns, Some(2 * MS as u64));
    assert_eq!(robot.last_heartbeat_age_ns, Some(MS as u64));
    assert!(robot.offset.is_some());
    assert_eq!(
        (
            robot.report.queue_depth,
            robot.report.last_chunk_accepted,
            robot.report.last_chunk_applied,
            robot.chunks_accepted
        ),
        (3, 7, 6, 9)
    );
    assert_eq!(robot.report.last_seq_seen, [(arm, 41)]);
    assert_eq!(robot.parts.get(&arm).map(String::as_str), Some("robot:arm"));
    assert_eq!(robot.data_path, DataPath::Session);

    let outputs = host.step(T0 + 3 * MS, Input::HealthOut);
    let sent = published(&outputs, &Topic::HostHealth);
    assert_eq!(labels(&outputs), ["publish health"]);
    let observer = host.attach(T0 + 3 * MS, "observer", Role::Observer);
    let health = auth::open_health(
        &mut observer.link.host_verifier(),
        &host.state.keys.host_health(),
        sent[0],
    )
    .expect("signed health");
    assert_eq!(
        (health.epoch, health.host_ns),
        (host.state.epoch(), T0 + 3 * MS)
    );
    let robot = health
        .links
        .iter()
        .find(|l| l.participant.as_ref() == Some(&pid("robot")))
        .expect("the robot's link");
    assert_eq!(
        (robot.heartbeats, robot.queue_depth, robot.rejected.clone()),
        (1, 3, vec![(Rejection::NoLease, 2)])
    );
}

fn report_from(client: &Client, sent_ns: i64) -> Input {
    Input::Report {
        from: client.id.clone(),
        generation: client.link.accept().generation,
        report: ParticipantReport {
            participant: client.id.clone(),
            epoch: Epoch(0),
            sent_ns,
            streams: Vec::new(),
            run: None,
        },
    }
}

fn reports_in_health(host: &mut Host, now: i64, observer: &Client) -> Vec<(String, Option<i64>)> {
    let outputs = host.step(now, Input::HealthOut);
    let sent = published(&outputs, &Topic::HostHealth);
    let health = auth::open_health(
        &mut observer.link.host_verifier(),
        &host.state.keys.host_health(),
        sent[0],
    )
    .expect("signed health");
    health
        .links
        .into_iter()
        .map(|l| {
            let id = l.participant.expect("a participant").to_string();
            (id, l.report.map(|r| r.sent_ns))
        })
        .collect()
}

#[test]
fn a_report_reaches_signed_health_only_from_a_participants_generation_in_effect() {
    let (mut host, _) = Host::new();
    let observer = host.attach(T0, "observer", Role::Observer);
    let old = host.attach(T0, "twin", Role::Observer);
    let (mut restarted, _) = host.handshake(T0 + MS, "twin");
    host.call(T0 + MS, &mut restarted, 1, attach("twin", Role::Observer))
        .result
        .expect("attached");
    let (mut late, _) = host.handshake(T0 + MS, "late");
    let mut stranger = report_from(&late, 4);
    if let Input::Report { from, report, .. } = &mut stranger {
        *from = pid("stranger");
        report.participant = pid("stranger");
    }

    for input in [
        report_from(&restarted, 1),
        report_from(&old, 2),
        report_from(&late, 3),
        stranger,
    ] {
        let outputs = host.step(T0 + 2 * MS, input);
        assert!(outputs.is_empty(), "{:?}", labels(&outputs));
    }
    host.call(T0 + 3 * MS, &mut late, 1, attach("late", Role::Observer))
        .result
        .expect("attached");

    assert_eq!(
        reports_in_health(&mut host, T0 + 4 * MS, &observer),
        [
            ("late".into(), None),
            ("observer".into(), None),
            ("twin".into(), Some(1)),
        ]
    );
}

#[test]
fn a_withdrawn_liveliness_token_loses_its_participant_a_lease_grace_later_unless_it_heartbeats() {
    let hint = T0 + 20 * MS;
    type Then = fn(&mut Host, &Client) -> Input;
    let cases: [(&str, Then, bool); 4] = [
        (
            "withdrawn",
            |host, twin| Input::Presence {
                key: host.state.keys.participant(&twin.id),
                deleted: true,
            },
            true,
        ),
        (
            "declared",
            |host, twin| Input::Presence {
                key: host.state.keys.participant(&twin.id),
                deleted: false,
            },
            false,
        ),
        (
            "anyone else's",
            |host, _| Input::Presence {
                key: host.state.keys.participant(&pid("other")),
                deleted: true,
            },
            false,
        ),
        (
            "not a participant's",
            |_, _| Input::Presence {
                key: "nowhere".into(),
                deleted: true,
            },
            false,
        ),
    ];
    for (case, then, lost) in cases {
        let (mut host, _) = Host::new();
        let twin = host.attach(T0, "twin", Role::Observer);
        let mut now = T0;
        while now + TICK < hint + GRACE {
            now += TICK;
            if now == hint {
                let input = then(&mut host, &twin);
                host.step(hint, input);
            }
            host.tick(now);
        }
        host.tick(hint + GRACE);
        assert!(
            host.state.snapshot().participant(&twin.id).is_some(),
            "{case}: at the grace"
        );
        host.tick(hint + GRACE + 1);
        let present = host.state.snapshot().participant(&twin.id).is_some();
        assert_eq!(!present, lost, "{case}: past the grace");
    }

    let (mut host, _) = Host::new();
    let twin = host.attach(T0, "twin", Role::Observer);
    let key = host.state.keys.participant(&twin.id);
    host.step(T0, Input::Presence { key, deleted: true });
    host.heartbeat(T0 + MS, &twin);
    let mut now = T0;
    while now < T0 + 2 * GRACE {
        now += TICK;
        host.tick(now);
    }
    assert!(
        host.state.snapshot().participant(&twin.id).is_some(),
        "a heartbeat clears the hint"
    );
}
