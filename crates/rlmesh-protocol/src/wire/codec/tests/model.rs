use super::super::model::{
    model_reply_from_pb, model_reply_to_pb, model_request_from_pb, model_request_to_pb,
};
use super::*;
use crate::wire::error::WireError;

fn read_request(buf: &[u8]) -> Result<ModelRequest, WireError> {
    model_request_from_pb(pb::ModelRequest::decode(Bytes::copy_from_slice(buf))?)
}

fn read_reply(buf: &[u8]) -> Result<(ModelReply, Option<EndpointTiming>), WireError> {
    model_reply_from_pb(pb::ModelReply::decode(Bytes::copy_from_slice(buf))?)
}

#[test]
fn model_messages_round_trip() {
    let mut g = Goldens::new("model");
    let slab = |b: u8| vec![Bytes::from(vec![b; 8]), Bytes::from(vec![b; 3])];
    let episode = |id: &str| ModelEpisode {
        id: id.into(),
        seed: Some(-4),
    };
    for request in [
        ModelRequest::Resolve(ModelResolve {
            route: "cartpole".into(),
            contract_json: "{}".into(),
            replan_every: 4,
            delivers_history: true,
            reads_advisories: true,
        }),
        ModelRequest::Predict(vec![ModelGroup {
            route: "cartpole".into(),
            episodes: vec![episode("a"), episode("b")],
            observation: slab(1),
            history: vec![ModelHistoryRow {
                observation: slab(2),
                episodes: vec![episode("a")],
                step: 3,
            }],
            step: Some(4),
            starts: Vec::new(),
        }]),
        ModelRequest::Reset {
            route: "cartpole".into(),
            episode_ids: vec!["a".into()],
        },
        ModelRequest::Release {
            route: "cartpole".into(),
        },
        ModelRequest::Describe,
        ModelRequest::ResetOptions {
            route: "cartpole".into(),
            episode: episode("a"),
            trial_index: Some(2),
        },
        ModelRequest::Predict(vec![ModelGroup {
            route: "lanes".into(),
            episodes: vec![episode("a"), episode("b")],
            observation: slab(6),
            history: Vec::new(),
            step: Some(9),
            starts: vec![ModelChunkStart { row: 1, step: 8 }],
        }]),
    ] {
        let sent = model_request_to_pb(&request).encode_to_vec();
        let decoded = read_request(g.add("model_request", &sent));
        assert_eq!(decoded.expect("decode"), request);
    }
    let fault = ModelFault {
        code: "INTERNAL".into(),
        message: "no".into(),
        recoverable: true,
    };
    for reply in [
        ModelReply::Resolved(ModelResolved {
            native_chunk: Some(8),
            history: Some((vec!["image".into()], false)),
            reset_options: true,
            advisories: vec![("caution".into(), "rebind_camera (allowed): ...".into())],
        }),
        ModelReply::Predicted(vec![Ok(vec![slab(5), slab(6)]), Err(fault.clone())]),
        ModelReply::Done,
        ModelReply::Described("{\"kind\":\"model\"}".into()),
        ModelReply::Options("{\"friction\":0.1}".into()),
        ModelReply::Fault(fault),
    ] {
        let timing = EndpointTiming {
            user_ns: Some(7),
            held_episodes: Some(2),
            ..EndpointTiming::default()
        };
        let sent = model_reply_to_pb(&reply, Some(&timing)).encode_to_vec();
        let decoded = read_reply(g.add("model_reply", &sent));
        assert_eq!(decoded.expect("decode"), (reply, Some(timing)));
    }
    let staged = EndpointTiming {
        user_ns: Some(30),
        queue_ns: Some(12),
        preprocess_ns: Some(10),
        lock_wait_ns: Some(4),
        forward_ns: Some(20),
        rows: Some(64),
        ..EndpointTiming::default()
    };
    let reply = ModelReply::Predicted(vec![Ok(vec![slab(5)])]);
    let sent = model_reply_to_pb(&reply, Some(&staged)).encode_to_vec();
    let decoded = read_reply(g.add("model_reply", &sent));
    assert_eq!(decoded.expect("decode"), (reply, Some(staged)));
    assert!(malformed(read_request(&[]), "model request", "no kind"));
    let past_the_rows = ModelRequest::Predict(vec![ModelGroup {
        episodes: vec![episode("a")],
        starts: vec![ModelChunkStart { row: 1, step: 8 }],
        ..ModelGroup::default()
    }]);
    assert!(malformed(
        read_request(&model_request_to_pb(&past_the_rows).encode_to_vec()),
        "model predict",
        "a chunk start for row 1 of 1"
    ));
    g.check();
}

#[test]
fn a_predict_request_written_in_segments_is_the_same_bytes_with_its_large_slabs_shared() {
    use crate::segments::{ALIGN, SHARED_MIN, SegmentBuf, Segments};
    use crate::wire::channel::{ChannelOp, ChannelRequest, Operation};
    let image = Bytes::from((0..2 * SHARED_MIN + 3).map(|i| i as u8).collect::<Vec<_>>());
    let state = Bytes::from(vec![3_u8; 24]);
    let predict = ModelRequest::Predict(vec![ModelGroup {
        route: "pixels".into(),
        episodes: vec![ModelEpisode {
            id: "a".into(),
            seed: None,
        }],
        observation: vec![image.clone(), state.clone()],
        history: vec![ModelHistoryRow {
            observation: vec![image.slice(1..), state.clone()],
            episodes: Vec::new(),
            step: 3,
        }],
        step: Some(4),
        starts: Vec::new(),
    }]);
    let request = ChannelRequest::new(2, ChannelOp::Call(Operation::Model(predict)));
    let want = encode_channel_request(&request);
    let mut out = Segments::new();
    let ChannelWire::Message(message) = ChannelMessage::request(&request) else {
        panic!("a large slab is not encoded at once");
    };
    message.encode_into(&mut out);
    let segments = out.finish();
    assert_eq!(segments.concat(), want);
    assert!(segments.iter().any(|s| s.as_ptr() == image.as_ptr()));
    assert!(segments.iter().any(|s| s.as_ptr() == image[1..].as_ptr()));
    assert!(segments.iter().all(|s| s.as_ptr() != state.as_ptr()));

    let arrived: Vec<&[u8]> = want.chunks(SHARED_MIN - 1).collect();
    let decoded = decode_channel_request(SegmentBuf::new(&arrived)).expect("decode");
    assert_eq!(decoded, request);
    let ChannelOp::Call(Operation::Model(ModelRequest::Predict(groups))) = decoded.op else {
        unreachable!()
    };
    assert_eq!(groups[0].observation[0].as_ptr().addr() % ALIGN, 0);
    assert_eq!(
        groups[0].history[0].observation[0].as_ptr().addr() % ALIGN,
        0
    );
}
