use super::*;

#[test]
fn lockstep_messages_round_trip() {
    let mut g = Goldens::new("lockstep");
    let reset = LockstepReset {
        epoch: Epoch(2),
        lanes: vec![0, 3],
        seeds: vec![11, 12],
        options_json: "{}".into(),
        episode_ids: vec![100, 101],
        lease_token: LeaseToken(3),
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
        epoch: Epoch(2),
        step: 41,
        lease_token: LeaseToken(3),
        lanes: Vec::new(),
        commands: vec![PartValues {
            channel: ChannelId(1),
            payload: Bytes::from(vec![1_u8; 32]),
        }],
    };
    let buf = Bytes::from(encode_lockstep_step(&step));
    g.add("lockstep_step", &buf);
    let decoded = decode_lockstep_step(buf.clone()).expect("decode");
    assert_eq!(decoded, step);
    assert!(
        buf.as_ptr_range()
            .contains(&decoded.commands[0].payload.as_ptr())
    );
    let reply = LockstepReply {
        epoch: Epoch(2),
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
    assert_eq!(
        decode_lockstep_reply(Bytes::copy_from_slice(
            g.add("lockstep_reply", &encode_lockstep_reply(&reply),)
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
        let buf = Bytes::from(encode_lockstep_response(&response));
        g.add("lockstep_response", &buf);
        assert_eq!(decode_lockstep_response(buf).expect("decode"), response);
    }
    for op in [LockstepOp::Reset(reset), LockstepOp::Probe] {
        g.add("lockstep_request", &encode_lockstep_request(&request(op)));
    }
    let probed = LockstepResponse {
        request_id: 5,
        result: LockstepResult::Probe,
    };
    g.add("lockstep_response", &encode_lockstep_response(&probed));
    g.check();
}

fn observed(payloads: Vec<Bytes>) -> LockstepResponse {
    LockstepResponse {
        request_id: 9,
        result: LockstepResult::Obs(Box::new(LockstepReply {
            epoch: Epoch(2),
            step: 41,
            observations: payloads
                .into_iter()
                .zip(1..)
                .map(|(payload, channel)| PartValues {
                    channel: ChannelId(channel),
                    payload,
                })
                .collect(),
            reward: Bytes::from(1.5_f32.to_le_bytes().to_vec()),
            terminated: Bytes::from_static(&[0]),
            truncated: Bytes::from_static(&[1]),
            episode_ids: vec![7],
            info_json: "{\"k\":1}".into(),
            timing: None,
        })),
    }
}

#[test]
fn a_response_written_in_segments_is_the_same_bytes_with_its_large_slabs_shared() {
    use crate::segments::{ALIGN, SHARED_MIN, SegmentBuf, Segments};
    let image = Bytes::from((0..3 * SHARED_MIN + 5).map(|i| i as u8).collect::<Vec<_>>());
    let state = Bytes::from(vec![3_u8; 24]);
    for response in [
        observed(vec![state.clone()]),
        observed(vec![image.clone(), state.clone(), image.slice(1..)]),
        observed(Vec::new()),
        LockstepResponse {
            request_id: 9,
            result: LockstepResult::Frame(image.clone()),
        },
        LockstepResponse {
            request_id: 9,
            result: LockstepResult::Failure("{}".into()),
        },
        LockstepResponse {
            request_id: 9,
            result: LockstepResult::Probe,
        },
    ] {
        let want = encode_lockstep_response(&response);
        let mut out = Segments::new();
        encode_lockstep_response_into(&response, &mut out);
        let segments = out.finish();
        assert_eq!(segments.concat(), want);

        let large = |payload: &Bytes| payload.len() >= SHARED_MIN;
        let slabs: Vec<&Bytes> = match &response.result {
            LockstepResult::Obs(reply) => reply.observations.iter().map(|o| &o.payload).collect(),
            LockstepResult::Frame(frame) => vec![frame],
            _ => Vec::new(),
        };
        for slab in &slabs {
            assert_eq!(
                segments.iter().any(|s| s.as_ptr() == slab.as_ptr()),
                large(slab),
                "a slab of {} bytes",
                slab.len()
            );
        }

        for cuts in [
            vec![],
            vec![1],
            vec![want.len() / 2],
            vec![10, SHARED_MIN, 2 * SHARED_MIN],
        ] {
            let mut parts = Vec::new();
            let mut at = 0;
            for cut in cuts.into_iter().map(|cut| cut.min(want.len())) {
                parts.push(&want[at..cut]);
                at = cut;
            }
            parts.push(&want[at..]);
            let decoded = decode_lockstep_response(SegmentBuf::new(&parts)).expect("decode");
            assert_eq!(decoded, response);
            if let LockstepResult::Obs(reply) = &decoded.result {
                for observed in reply.observations.iter().filter(|o| large(&o.payload)) {
                    assert_eq!(observed.payload.as_ptr().addr() % ALIGN, 0);
                }
            }
        }
    }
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
