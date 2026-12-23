use super::super::lockstep::{
    lockstep_request_from_pb, lockstep_request_to_pb, lockstep_response_from_pb,
    lockstep_response_to_pb,
};
use super::*;
use crate::wire::error::WireError;

fn request_bytes(request: &LockstepRequest) -> Bytes {
    lockstep_request_to_pb(request).encode_to_vec().into()
}

fn read_request(buf: Bytes) -> Result<LockstepRequest, WireError> {
    lockstep_request_from_pb(pb::LockstepRequest::decode(buf)?)
}

fn response_bytes(response: &LockstepResponse) -> Bytes {
    lockstep_response_to_pb(response).encode_to_vec().into()
}

fn read_response(buf: Bytes) -> Result<LockstepResponse, WireError> {
    lockstep_response_from_pb(pb::LockstepResponse::decode(buf)?)
}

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
    let round_trip = |r: &LockstepRequest| read_request(request_bytes(r));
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
    let mut sent = lockstep_request_to_pb(&request(LockstepOp::Step(step.clone())));
    let Some(pb::lockstep_request::Op::Step(sent_step)) = &mut sent.op else {
        unreachable!()
    };
    (sent_step.epoch, sent_step.lease_token) = (2, 3);
    g.add("lockstep_step", &sent_step.encode_to_vec());
    let buf = Bytes::from(sent.encode_to_vec());
    let LockstepOp::Step(decoded) = read_request(buf.clone()).expect("decode").op else {
        panic!("not a step");
    };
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
            g.add("lockstep_reply", &reply.encode_to_vec());
        }
        let buf = Bytes::from(sent.encode_to_vec());
        g.add("lockstep_response", &buf);
        assert_eq!(read_response(buf).expect("decode"), response);
    }
    for op in [LockstepOp::Reset(reset), LockstepOp::Probe] {
        let mut sent = lockstep_request_to_pb(&request(op.clone()));
        if let Some(pb::lockstep_request::Op::Reset(reset)) = &mut sent.op {
            (reset.epoch, reset.lease_token) = (2, 3);
        }
        let buf = Bytes::from(sent.encode_to_vec());
        g.add("lockstep_request", &buf);
        assert_eq!(read_request(buf).expect("decode"), request(op));
    }
    let probed = LockstepResponse {
        request_id: 5,
        result: LockstepResult::Probe,
    };
    g.add("lockstep_response", &response_bytes(&probed));
    g.check();
}

#[test]
fn a_step_a_reset_and_an_answer_go_out_without_the_sessions_fields() {
    use pb::lockstep_request::Op;
    let sent = |op| lockstep_request_to_pb(&LockstepRequest { request_id: 0, op }).op;
    let Some(Op::Step(step)) = sent(LockstepOp::Step(LockstepStep::default())) else {
        panic!("not a step");
    };
    assert_eq!((step.epoch, step.lease_token), (0, 0));
    let Some(Op::Reset(reset)) = sent(LockstepOp::Reset(LockstepReset::default())) else {
        panic!("not a reset");
    };
    assert_eq!((reset.epoch, reset.lease_token), (0, 0));
    let answer = lockstep_response_to_pb(&LockstepResponse {
        request_id: 0,
        result: LockstepResult::Obs(Box::default()),
    });
    let Some(pb::lockstep_response::Result::Obs(reply)) = answer.result else {
        panic!("not an observation");
    };
    assert_eq!(reply.epoch, 0);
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
        let buf = request_bytes(&request);
        g.add("lockstep_request", &buf);
        assert_eq!(read_request(buf).expect("decode"), request);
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
    let buf = response_bytes(&response);
    g.add("lockstep_response", &buf);
    assert_eq!(read_response(buf).expect("decode"), response);
    g.check();

    let refused = |play: LockstepPlay, why: &str| {
        let request = LockstepRequest {
            request_id: 6,
            op: LockstepOp::Play(Box::new(play)),
        };
        malformed(read_request(request_bytes(&request)), "lockstep play", why)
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
            read_response(response_bytes(&response)),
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
    let decoded = read_response(Bytes::from(message.encode_to_vec())).expect("decode");
    let LockstepResult::Ticks(ticks) = decoded.result else {
        panic!("{decoded:?}");
    };
    assert_eq!(ticks.end.map(|end| end.stop), Some(PlayStop::Unspecified));
}
