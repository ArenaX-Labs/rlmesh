use super::super::lockstep::{lockstep_request_to_pb, lockstep_response_to_pb};
use super::*;

#[test]
fn lockstep_messages_round_trip() {
    let mut g = Goldens::new("lockstep");
    let reset = LockstepReset {
        lanes: vec![0, 3],
        seeds: vec![11, 12],
        options_json: "{}".into(),
        episode_ids: vec![100, 101],
    };
    let request = |op| LockstepRequest { request_id: 5, op };
    let round_trip =
        |r: &LockstepRequest| decode_lockstep_request(Bytes::from(encode_lockstep_request(r)));
    for op in [
        LockstepOp::Reset(reset.clone()),
        LockstepOp::Render(2),
        LockstepOp::Probe,
    ] {
        assert_eq!(
            round_trip(&request(op.clone())).expect("decode"),
            request(op)
        );
    }
    let mut bad = reset.clone();
    bad.seeds.push(13);
    assert!(malformed(
        round_trip(&request(LockstepOp::Reset(bad))),
        "lockstep reset",
        "3 seeds for 2 lanes"
    ));
    let step = LockstepStep {
        step: 41,
        lanes: Vec::new(),
        commands: vec![PartValues {
            channel: ChannelId(1),
            payload: Bytes::from(vec![1_u8; 32]),
        }],
    };
    let buf = Bytes::from(
        pb::LockstepStep {
            epoch: 2,
            lease_token: 3,
            ..pb::LockstepStep::decode(&encode_lockstep_step(&step)[..]).expect("decode")
        }
        .encode_to_vec(),
    );
    g.add("lockstep_step", &buf);
    let decoded = decode_lockstep_step(buf.clone()).expect("decode");
    assert_eq!(decoded, step);
    assert!(
        buf.as_ptr_range()
            .contains(&decoded.commands[0].payload.as_ptr())
    );
    let reply = LockstepReply {
        step: 41,
        observations: vec![PartValues {
            channel: ChannelId(4),
            payload: Bytes::from(vec![2_u8; 16]),
        }],
        reward: Bytes::from(1.5_f32.to_le_bytes().to_vec()),
        terminated: Bytes::from_static(&[0]),
        truncated: Bytes::from_static(&[1]),
        episode_ids: vec![7],
        info_json: String::new(),
        timing: Some(EndpointTiming {
            total_ns: Some(9),
            lane_skew_ns: Some(1),
            ..EndpointTiming::default()
        }),
    };
    let session_reply = |reply: &LockstepReply| pb::LockstepReply {
        epoch: 2,
        ..pb::LockstepReply::decode(&encode_lockstep_reply(reply)[..]).expect("decode")
    };
    assert_eq!(
        decode_lockstep_reply(Bytes::copy_from_slice(
            g.add("lockstep_reply", &session_reply(&reply).encode_to_vec(),)
        ))
        .expect("decode"),
        reply
    );
    for result in [
        LockstepResult::Obs(Box::new(reply)),
        LockstepResult::Frame(Bytes::from_static(b"png")),
        LockstepResult::Failure("{}".into()),
    ] {
        let response = LockstepResponse {
            request_id: 5,
            result,
        };
        let mut sent = lockstep_response_to_pb(&response);
        if let Some(pb::lockstep_response::Result::Obs(reply)) = &mut sent.result {
            reply.epoch = 2;
        }
        let buf = Bytes::from(sent.encode_to_vec());
        g.add("lockstep_response", &buf);
        assert_eq!(decode_lockstep_response(buf).expect("decode"), response);
    }
    for op in [LockstepOp::Reset(reset), LockstepOp::Probe] {
        let mut sent = lockstep_request_to_pb(&request(op.clone()));
        if let Some(pb::lockstep_request::Op::Reset(reset)) = &mut sent.op {
            (reset.epoch, reset.lease_token) = (2, 3);
        }
        let buf = Bytes::from(sent.encode_to_vec());
        g.add("lockstep_request", &buf);
        assert_eq!(decode_lockstep_request(buf).expect("decode"), request(op));
    }
    let probed = LockstepResponse {
        request_id: 5,
        result: LockstepResult::Probe,
    };
    g.add("lockstep_response", &encode_lockstep_response(&probed));
    g.check();
}

#[test]
fn plays_ticks_and_plans_round_trip() {
    let mut g = Goldens::new("lockstep_play");
    let commands = vec![PartValues {
        channel: ChannelId(1),
        payload: Bytes::from(vec![3_u8; 24]),
    }];
    let play = LockstepPlay {
        lanes: vec![2],
        start: 16,
        count: 3,
        commands: commands.clone(),
        observe_every: false,
        observe_at: vec![1],
        renders: vec![TickLanes {
            tick: 2,
            lanes: vec![2],
        }],
        max_hold_us: 5_000,
        max_reply_bytes: 262_144,
        observe_stop: true,
    };
    let plan = LockstepPlan {
        lanes: Vec::new(),
        count: 3,
        commands,
    };
    for op in [
        LockstepOp::Play(Box::new(play.clone())),
        LockstepOp::Plan(plan),
    ] {
        let request = LockstepRequest { request_id: 6, op };
        let buf = Bytes::from(encode_lockstep_request(&request));
        g.add("lockstep_request", &buf);
        assert_eq!(decode_lockstep_request(buf).expect("decode"), request);
    }
    let ticks = LockstepTicks {
        first: 1,
        count: 2,
        reward: Bytes::from([0.5_f64, 1.0].map(f64::to_le_bytes).concat()),
        terminated: Bytes::from_static(&[0, 1]),
        truncated: Bytes::from_static(&[0, 0]),
        info_json: vec![String::new(), "{\"k\":1}".into()],
        timing: vec![
            EndpointTiming {
                user_ns: Some(5),
                ..EndpointTiming::default()
            },
            EndpointTiming::default(),
        ],
        observations: vec![TickParts {
            tick: 2,
            parts: vec![PartValues {
                channel: ChannelId(4),
                payload: Bytes::from(vec![2_u8; 8]),
            }],
        }],
        renders: vec![TickRender {
            tick: 2,
            lane: 2,
            png: Bytes::from_static(b"png"),
        }],
        end: Some(PlayEnd {
            played: 3,
            stop: PlayStop::EpisodeEnd,
        }),
    };
    let response = LockstepResponse {
        request_id: 6,
        result: LockstepResult::Ticks(Box::new(ticks.clone())),
    };
    let buf = Bytes::from(encode_lockstep_response(&response));
    g.add("lockstep_response", &buf);
    assert_eq!(decode_lockstep_response(buf).expect("decode"), response);
    g.check();

    let refused = |play: LockstepPlay, why: &str| {
        let request = LockstepRequest {
            request_id: 6,
            op: LockstepOp::Play(Box::new(play)),
        };
        malformed(
            decode_lockstep_request(Bytes::from(encode_lockstep_request(&request))),
            "lockstep play",
            why,
        )
    };
    for count in [0, MAX_PLAY_TICKS + 1] {
        assert!(refused(
            LockstepPlay {
                count,
                observe_at: Vec::new(),
                renders: Vec::new(),
                ..play.clone()
            },
            "outside 1 to 1024"
        ));
    }
    assert!(refused(
        LockstepPlay {
            observe_at: vec![1, 1],
            ..play.clone()
        },
        "observe_at must be ascending"
    ));
    assert!(refused(
        LockstepPlay {
            renders: vec![TickLanes {
                tick: 3,
                lanes: vec![2],
            }],
            ..play.clone()
        },
        "renders must be ascending"
    ));
    assert!(refused(
        LockstepPlay {
            renders: vec![TickLanes {
                tick: 1,
                lanes: Vec::new(),
            }],
            ..play
        },
        "names no lane"
    ));
    let short = |ticks: LockstepTicks, why: &str| {
        let response = LockstepResponse {
            request_id: 6,
            result: LockstepResult::Ticks(Box::new(ticks)),
        };
        malformed(
            decode_lockstep_response(Bytes::from(encode_lockstep_response(&response))),
            "lockstep ticks",
            why,
        )
    };
    assert!(short(
        LockstepTicks {
            info_json: Vec::new(),
            ..ticks.clone()
        },
        "0 infos for 2 ticks"
    ));
    assert!(short(
        LockstepTicks { first: 3, ..ticks },
        "outside the ticks"
    ));
}

#[test]
fn an_unknown_stop_reads_as_unspecified() {
    let message = pb::LockstepResponse {
        request_id: 6,
        result: Some(pb::lockstep_response::Result::Ticks(pb::LockstepTicks {
            end: Some(pb::PlayEnd {
                played: 0,
                stop: 99,
            }),
            ..pb::LockstepTicks::default()
        })),
    };
    let decoded = decode_lockstep_response(Bytes::from(message.encode_to_vec())).expect("decode");
    let LockstepResult::Ticks(ticks) = decoded.result else {
        panic!("{decoded:?}");
    };
    assert_eq!(ticks.end.map(|end| end.stop), Some(PlayStop::Unspecified));
}
