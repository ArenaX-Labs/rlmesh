use super::*;
use crate::crypto::Security;
use crate::wire::channel::{
    Answer, ChannelAccept, ChannelBody, ChannelHandshake, ChannelHello, ChannelLimits, ChannelOp,
    ChannelPart, ChannelReply, ChannelRequest, Operation, Profile, ServerKind,
};
use crate::wire::version::PAIR_REVISION;

/// A literal: the session's revision may move and leave the pair's frozen vectors alone.
const SESSION_REVISION: u32 = 4;

fn accept() -> ChannelAccept {
    ChannelAccept {
        profile: Profile::Pair,
        server_kind: Some(ServerKind::Env),
        generation: 3,
        up_key_id: 5,
        down_key_id: 6,
        security: Some(Security::Mac),
        limits: Some(ChannelLimits {
            max_message_bytes: 64 << 20,
            idle_timeout_ms: 30_000,
            reply_window: 8,
            max_in_flight: 256,
        }),
        supports: vec!["stream.chunks".into()],
        requires: vec!["frame.fixed".into()],
        pair_revision: PAIR_REVISION,
        wire_revision: SESSION_REVISION,
        suites: vec![1],
    }
}

#[test]
fn pair_handshake_fields_round_trip() {
    let mut g = Goldens::new("channel");
    let hello = ChannelHandshake {
        client: pid("driver"),
        noise: vec![9; 96],
        profile: Profile::Pair,
        pair_revision: PAIR_REVISION,
        wire_revision: SESSION_REVISION,
        server: None,
        suite: 1,
        offered_suites: vec![1],
    };
    assert_eq!(
        decode_channel_handshake(g.add("channel_handshake", &encode_channel_handshake(&hello)))
            .expect("decode"),
        hello
    );
    let named = ChannelHandshake {
        server: Some(pid("cartpole")),
        ..hello.clone()
    };
    assert_eq!(
        decode_channel_handshake(g.add("channel_handshake", &encode_channel_handshake(&named)))
            .expect("decode"),
        named
    );
    let offering = ChannelHandshake {
        offered_suites: vec![1, 0x8000_0001],
        ..named.clone()
    };
    assert_eq!(
        decode_channel_handshake(g.add("channel_handshake", &encode_channel_handshake(&offering)))
            .expect("decode"),
        offering
    );
    let refusal = CtlError::new(CtlStatus::Incompatible, "no common suite");
    let reply = encode_handshake_refusal_with_suites(&refusal, &[1, 0x8000_0001]);
    assert_eq!(
        decode_handshake_reply(g.add("handshake_refusal", &reply)).expect("decode"),
        Err(refusal)
    );
    assert_eq!(decode_handshake_reply_suites(&reply), [1, 0x8000_0001]);
    let session = decode_handshake_request(&encode_channel_handshake(&hello)).expect("decode");
    assert_eq!(session.participant, pid("driver"));
    assert_eq!(session.noise, hello.noise);
    assert_eq!(
        decode_channel_handshake(&encode_handshake_request(&HandshakeRequest {
            participant: pid("arm"),
            noise: vec![1],
            wire_revision: SESSION_REVISION,
        }))
        .expect("decode")
        .profile,
        Profile::Unspecified
    );

    let model = ChannelAccept {
        server_kind: Some(ServerKind::Model),
        security: Some(Security::Seal),
        supports: Vec::new(),
        requires: Vec::new(),
        suites: vec![1, 77],
        ..accept()
    };
    for accept in [accept(), model] {
        assert_eq!(
            decode_channel_accept(g.add("channel_accept", &encode_channel_accept(&accept)))
                .expect("decode"),
            accept
        );
    }
    let unset = ChannelAccept {
        profile: Profile::Unspecified,
        server_kind: None,
        security: None,
        limits: None,
        suites: Vec::new(),
        ..accept()
    };
    assert_eq!(
        decode_channel_accept(&encode_channel_accept(&unset)).expect("decode"),
        unset
    );
    for (field, why) in [
        (
            pb::HandshakeAccept {
                profile: 9,
                ..pb::HandshakeAccept::default()
            },
            "unknown profile 9",
        ),
        (
            pb::HandshakeAccept {
                server_kind: 9,
                ..pb::HandshakeAccept::default()
            },
            "unknown server kind 9",
        ),
        (
            pb::HandshakeAccept {
                security: 9,
                ..pb::HandshakeAccept::default()
            },
            "unknown security 9",
        ),
    ] {
        assert!(malformed(
            decode_channel_accept(&field.encode_to_vec()),
            "handshake accept",
            why
        ));
    }
    g.check();
}

#[test]
fn an_offer_decodes_to_the_same_ids_packed_or_unpacked() {
    let packed = encode_channel_handshake(&ChannelHandshake {
        client: pid("driver"),
        noise: vec![9; 96],
        profile: Profile::Pair,
        pair_revision: PAIR_REVISION,
        wire_revision: SESSION_REVISION,
        server: None,
        suite: 1,
        offered_suites: vec![1, 300],
    });
    let mut unpacked = pb::HandshakeRequest::decode(&packed[..]).expect("decode");
    unpacked.offered_suites.clear();
    let mut unpacked = unpacked.encode_to_vec();
    unpacked.extend_from_slice(&[8 << 3, 1, 8 << 3, 0xac, 0x02]);
    assert_ne!(packed, unpacked, "two encodings");
    let a = decode_channel_handshake(&packed).expect("packed");
    let b = decode_channel_handshake(&unpacked).expect("unpacked");
    assert_eq!(a.offered_suites, [1, 300]);
    assert_eq!(
        b.offered_suites, a.offered_suites,
        "the same ids, so the same prologue"
    );
}

#[test]
fn a_refusal_names_the_servers_suites_and_a_reader_bounds_them() {
    let refusal = CtlError::new(CtlStatus::Incompatible, "no common suite");
    let reply = encode_handshake_refusal_with_suites(&refusal, &[1, 77]);
    assert_eq!(
        decode_handshake_reply(&reply).expect("decode"),
        Err(refusal.clone())
    );
    assert_eq!(decode_handshake_reply_suites(&reply), [1, 77]);
    let nine: Vec<u32> = (1..=9).collect();
    let reply = encode_handshake_refusal_with_suites(&refusal, &nine);
    assert!(
        decode_handshake_reply_suites(&reply).is_empty(),
        "over 8: no hint"
    );
    assert!(decode_handshake_reply_suites(&encode_handshake_reply(&Ok(vec![1]))).is_empty());
}

#[test]
fn pair_requests_and_replies_round_trip() {
    let mut g = Goldens::new("channel_messages");
    let step = LockstepRequest {
        request_id: 0,
        op: LockstepOp::Step(LockstepStep {
            step: 4,
            commands: vec![PartValues {
                channel: ChannelId(1),
                payload: Bytes::from(vec![1_u8; 8]),
            }],
            ..LockstepStep::default()
        }),
    };
    let requests = [
        ChannelOp::Hello(ChannelHello {
            supports: vec!["stream.chunks".into()],
            requires: vec!["frame.fixed".into()],
            build: "rlmesh 0.2.0".into(),
            pair_revision: 1,
        }),
        ChannelOp::KeepAlive,
        ChannelOp::Close,
        ChannelOp::Cancel(7),
        ChannelOp::Call(Operation::Env(step)),
        ChannelOp::Call(Operation::Model(ModelRequest::Describe)),
    ];
    for (id, op) in (1..).zip(requests) {
        let request = ChannelRequest::new(id, op);
        let decoded = decode_channel_request(Bytes::copy_from_slice(
            g.add("channel_request", &encode_channel_request(&request)),
        ));
        assert_eq!(decoded.expect("decode"), request);
    }
    let session_fields = ChannelRequest {
        epoch: 2,
        lease_token: 3,
        tick: 4,
        ..ChannelRequest::new(9, ChannelOp::KeepAlive)
    };
    assert_eq!(
        decode_channel_request(Bytes::copy_from_slice(
            g.add("channel_request", &encode_channel_request(&session_fields))
        ))
        .expect("decode"),
        session_fields
    );
    assert!(malformed(
        decode_channel_request(Bytes::from(
            pb::ChannelRequest {
                request_id: 1,
                ..pb::ChannelRequest::default()
            }
            .encode_to_vec()
        )),
        "channel request",
        "no operation"
    ));

    let obs = LockstepResponse {
        request_id: 0,
        result: LockstepResult::Frame(Bytes::from_static(b"png")),
    };
    let reply = |result, index, last| ChannelReply {
        request_id: 5,
        result,
        index,
        last,
    };
    for r in [
        reply(Ok(Some(ChannelBody::Welcome(3))), 0, true),
        reply(Ok(Some(ChannelBody::Working)), 1, false),
        reply(Ok(Some(ChannelBody::Answer(Answer::Env(obs)))), 1, true),
        reply(
            Ok(Some(ChannelBody::Answer(Answer::Model(
                Box::new(ModelReply::Done),
                Some(EndpointTiming {
                    user_ns: Some(4),
                    ..EndpointTiming::default()
                }),
            )))),
            0,
            true,
        ),
        reply(Ok(None), 0, true),
        reply(
            Err(CtlError::new(CtlStatus::Busy, "serving another client")),
            0,
            true,
        ),
        reply(
            Err(CtlError::new(CtlStatus::Expired, "older than the window")),
            0,
            true,
        ),
    ] {
        let decoded = decode_channel_reply(Bytes::copy_from_slice(
            g.add("channel_reply", &encode_channel_reply(&r)),
        ));
        assert_eq!(decoded.expect("decode"), r);
    }
    let ticked = pb::ChannelReply {
        request_id: 5,
        status: pb::CtlStatus::Ok as i32,
        last: true,
        tick: 9,
        ..pb::ChannelReply::default()
    };
    assert_eq!(
        decode_channel_reply(Bytes::copy_from_slice(
            g.add("channel_reply", &ticked.encode_to_vec())
        ))
        .expect("decode"),
        reply(Ok(None), 0, true),
        "a pair ignores the reserved tick"
    );
    assert!(malformed(
        decode_channel_reply(Bytes::from(pb::ChannelReply::default().encode_to_vec())),
        "channel reply",
        "no status"
    ));
    g.check();
}

#[test]
fn an_env_describe_and_its_description_round_trip_on_a_pair_only() {
    use crate::wire::LockstepDescription;
    let mut g = Goldens::new("channel_describe");
    let request = ChannelRequest::new(2, ChannelOp::Call(Operation::EnvDescribe));
    let bytes = encode_channel_request(&request);
    assert_eq!(
        decode_channel_request(Bytes::copy_from_slice(g.add("channel_request", &bytes)))
            .expect("decode"),
        request
    );
    let description = LockstepDescription {
        parts: vec![
            crate::wire::part::tests::arm(),
            crate::wire::part::tests::camera(),
        ],
        spec_version: 1,
        clocks: vec![ClockMode::Wall, ClockMode::Virtual],
        chunk_ticks: 8,
        tick_hz: 50.0,
        lanes: 4,
        requires: vec!["frames.zstd".into()],
    };
    let answer = |description| ChannelReply {
        request_id: 2,
        result: Ok(Some(ChannelBody::Answer(Answer::EnvDescription(Box::new(
            description,
        ))))),
        index: 0,
        last: true,
    };
    let bytes = encode_channel_reply(&answer(description.clone()));
    let refused = decode_channel_reply(Bytes::copy_from_slice(g.add("channel_reply", &bytes)));
    assert!(
        matches!(refused, Err(crate::wire::error::WireError::Newer(why)) if why.contains("x.depth for part wrist/cam"))
    );
    let mut known = description;
    known.requires = vec![crate::wire::version::PAIR_REPLIES.into()];
    known.parts[1].requires.clone_from(&known.requires);
    let reply = answer(known);
    assert!(reply.is_answer());
    let known = encode_channel_reply(&reply);
    assert_eq!(
        decode_channel_reply(Bytes::copy_from_slice(&known)).expect("decode"),
        reply
    );
    let unset = ChannelReply {
        result: Ok(Some(ChannelBody::Answer(Answer::EnvDescription(
            Box::default(),
        )))),
        ..reply
    };
    assert_eq!(
        decode_channel_reply(Bytes::from(encode_channel_reply(&unset))).expect("decode"),
        unset
    );
    let stepped = ChannelReply {
        result: Ok(Some(ChannelBody::Answer(Answer::EnvDescription(Box::new(
            LockstepDescription {
                clocks: vec![ClockMode::Stepped],
                chunk_ticks: 16,
                lanes: 1,
                ..LockstepDescription::default()
            },
        ))))),
        ..unset
    };
    assert_eq!(
        decode_channel_reply(Bytes::copy_from_slice(
            g.add("channel_reply", &encode_channel_reply(&stepped))
        ))
        .expect("decode"),
        stepped
    );
    g.add("channel_reply", &known);
    g.check();

    let later = pb::LockstepDescription {
        clocks: vec![
            pb::ClockMode::Unspecified as i32,
            99,
            pb::ClockMode::Stepped as i32,
            pb::ClockMode::Wall as i32,
        ],
        ..pb::LockstepDescription::default()
    };
    let checked = super::super::describe::check_reply(Bytes::new()).expect("nothing to refuse");
    let decoded = super::super::describe::description_from_pb(later, checked)
        .expect("a later clock is skipped");
    assert_eq!(decoded.clocks, vec![ClockMode::Stepped, ClockMode::Wall]);

    let describe = pb::LockstepRequest {
        request_id: 1,
        op: Some(pb::lockstep_request::Op::Describe(pb::LockstepDescribe {})),
    };
    assert!(malformed(
        decode_lockstep_request(Bytes::from(describe.encode_to_vec())),
        "lockstep request",
        "a describe is a pair request"
    ));
    let described = pb::LockstepResponse {
        request_id: 1,
        result: Some(pb::lockstep_response::Result::Description(
            pb::LockstepDescription::default(),
        )),
    };
    assert!(malformed(
        decode_lockstep_response(Bytes::from(described.encode_to_vec())),
        "lockstep response",
        "a description answers a pair request"
    ));
}

#[test]
fn a_part_of_an_answer_round_trips_and_its_data_may_stay_where_it_is() {
    use super::super::channel::{decode_channel_reply_in_place, encode_channel_part};
    let mut g = Goldens::new("channel_parts");
    let whole = encode_channel_reply(&ChannelReply {
        request_id: 5,
        result: Ok(Some(ChannelBody::Answer(Answer::Env(LockstepResponse {
            request_id: 0,
            result: LockstepResult::Frame(Bytes::from_static(b"twelve bytes")),
        })))),
        index: 0,
        last: true,
    });
    let whole = Bytes::copy_from_slice(g.add("channel_reply", &whole));
    let half = whole.len() / 2;
    for (index, data, more, size) in [
        (0, whole.slice(..half), true, whole.len() as u64),
        (1, whole.slice(half..), false, 0),
    ] {
        let reply = ChannelReply {
            request_id: 5,
            result: Ok(Some(ChannelBody::Part(ChannelPart {
                data: data.clone(),
                more,
                size,
            }))),
            index,
            last: !more,
        };
        assert!(reply.is_answer());
        let bytes = encode_channel_reply(&reply);
        let bytes = Bytes::copy_from_slice(g.add("channel_reply", &bytes));
        assert_eq!(decode_channel_reply(bytes.clone()).expect("decode"), reply);

        let segments = vec![data.slice(..3), data.slice(3..)];
        let pieces = encode_channel_part(5, index, !more, segments, more, size);
        assert_eq!(pieces.concat(), bytes, "the codec's own bytes");

        let (left, at) = decode_channel_reply_in_place(bytes.clone()).expect("decode");
        assert_eq!(bytes.slice(at), data);
        let Ok(Some(ChannelBody::Part(part))) = left.result else {
            panic!("not a part: {left:?}");
        };
        assert_eq!((part.data.len(), part.more, part.size), (0, more, size));
    }
    g.check();

    // Fields in another order, one twice and an unknown one: read as prost reads them.
    let odd: &[&[u8]] = &[
        &[0xb2, 0x01, 11],
        &[0x18, 9, 0x0a, 2, 1, 2, 0x20, 7, 0x0a, 1, 3],
        &[0x10, 1, 0x08, 5, 0x30, 1],
    ];
    let odd = Bytes::from(odd.concat());
    let (left, at) = decode_channel_reply_in_place(odd.clone()).expect("decode");
    let prost = pb::ChannelReply::decode(odd.clone()).expect("decode");
    let Some(pb::channel_reply::Body::Part(part)) = prost.body else {
        panic!("not a part: {prost:?}");
    };
    assert_eq!(part.data, odd.slice(at));
    let Ok(Some(ChannelBody::Part(read))) = left.result else {
        panic!("not a part: {left:?}");
    };
    assert_eq!((read.more, read.size), (part.more, part.size));
    assert_eq!(
        (left.request_id, left.index),
        (prost.request_id, prost.index)
    );
    for cut in 1..odd.len() {
        let short = odd.slice(..cut);
        let ok = pb::CtlStatus::Ok as i32;
        assert_eq!(
            decode_channel_reply(short.clone()).is_ok(),
            pb::ChannelReply::decode(short).is_ok_and(|reply| reply.status == ok),
            "cut at {cut}"
        );
    }
    let long: &[&[u8]] = &[
        &[0x10, 1, 0xb2, 0x01, 4, 0x0a, 3, 1, 2, 3],
        &[0x10, 1, 0xb2, 0x01, 1, 0x18, 9],
        &[0x10, 1, 0xb2, 0x01, 0xff, 0xff, 0xff, 0xff, 0x0f],
        &[0x10, 1, 0xb0, 0x01, 1],
    ];
    for long in long {
        assert!(decode_channel_reply(*long).is_err(), "{long:?}");
        assert!(pb::ChannelReply::decode(*long).is_err(), "{long:?}");
    }
}

#[test]
fn a_kept_pair_message_encodes_to_the_codecs_bytes() {
    use crate::segments::Segments;
    use crate::wire::codec::{ChannelMessage, ChannelWire};
    let encoded = |wire: ChannelWire| match wire {
        ChannelWire::Encoded(bytes) => bytes,
        ChannelWire::Message(message) => {
            let mut out = Segments::new();
            message.encode_into(&mut out);
            assert_eq!(out.len(), message.encoded_len());
            out.finish().concat()
        }
    };
    let frame = |len: usize| {
        Answer::Env(LockstepResponse {
            request_id: 0,
            result: LockstepResult::Frame(Bytes::from(vec![5; len])),
        })
    };
    for len in [8, 1 << 20] {
        let reply = ChannelReply {
            request_id: 3,
            result: Ok(Some(ChannelBody::Answer(frame(len)))),
            index: 1,
            last: true,
        };
        assert_eq!(
            encoded(ChannelMessage::reply(&reply)),
            encode_channel_reply(&reply)
        );
        let request = ChannelRequest::new(
            4,
            ChannelOp::Call(Operation::Env(LockstepRequest {
                request_id: 0,
                op: LockstepOp::Render(len as u32),
            })),
        );
        assert_eq!(
            encoded(ChannelMessage::request(&request)),
            encode_channel_request(&request)
        );
    }
}

/// Reads a reply as [`decode_channel_reply`] does and as a client does, whole and joined from
/// parts: all three must agree.
fn read_every_way(reply: Bytes) -> Result<ChannelReply, crate::wire::error::WireError> {
    use super::super::channel::{decode_channel_body, decode_channel_reply_in_place};
    let read = decode_channel_reply(reply.clone());
    let in_place = decode_channel_reply_in_place(reply.clone());
    let body = decode_channel_body(reply);
    match &read {
        Ok(read) => {
            assert_eq!(&in_place.expect("in place").0, read);
            assert_eq!(Ok(body.expect("its body")), read.result);
        }
        Err(err) => {
            assert_eq!(in_place.expect_err("in place").to_string(), err.to_string());
            assert_eq!(body.expect_err("its body").to_string(), err.to_string());
        }
    }
    read
}

#[test]
fn a_later_description_is_refused_by_what_it_requires_before_anything_else_of_it() {
    use pb::lockstep_response::Result as R;
    let answer = |description: pb::LockstepDescription| {
        let reply = pb::ChannelReply {
            request_id: 1,
            status: pb::CtlStatus::Ok as i32,
            last: true,
            body: Some(pb::channel_reply::Body::Env(pb::LockstepResponse {
                request_id: 1,
                result: Some(R::Description(description)),
            })),
            ..pb::ChannelReply::default()
        };
        read_every_way(Bytes::from(reply.encode_to_vec()))
            .expect_err("a later env")
            .to_string()
    };
    let field = pb::FieldSpec {
        name: "image".into(),
        dtype: crate::wire::DType::U8 as u32,
        ..pb::FieldSpec::default()
    };
    let part = pb::PartSpec {
        path: "scene/cam".into(),
        fields: vec![field.clone()],
        priority: pb::ChannelPriority::Data as i32,
        owner: "later".into(),
        ..pb::PartSpec::default()
    };
    let unknown = [
        (
            pb::PartSpec {
                encoding: "av1".into(),
                ..part.clone()
            },
            "the part scene/cam has the encoding \"av1\"",
        ),
        (
            pb::PartSpec {
                fields: vec![pb::FieldSpec { dtype: 99, ..field }],
                ..part.clone()
            },
            "the field \"image\" has the dtype 99",
        ),
        (
            pb::PartSpec {
                priority: 99,
                ..part.clone()
            },
            "the part scene/cam has the priority 99",
        ),
        (
            pb::PartSpec {
                command: Some(pb::Command {
                    merge: 99,
                    ..pb::Command::default()
                }),
                ..part.clone()
            },
            "the command of the part scene/cam has the merge policy 99",
        ),
        (
            pb::PartSpec {
                path: "no such/path".into(),
                ..part.clone()
            },
            "path",
        ),
        (
            pb::PartSpec {
                names: vec![String::new(); 1 << 16],
                ..part
            },
            "more than 65536",
        ),
    ];
    for (mut part, why) in unknown {
        let alone = pb::LockstepDescription {
            parts: vec![part.clone()],
            spec_version: 1,
            ..pb::LockstepDescription::default()
        };
        let refused = answer(alone.clone());
        assert!(refused.contains(why), "{refused}");
        if why.starts_with("the ") {
            assert!(refused.contains("a newer rlmesh may know it"), "{refused}");
        }

        let mut named = alone.clone();
        named.requires = vec!["replies.several".into(), "frames.av1".into()];
        assert!(answer(named).starts_with("it requires frames.av1, which"));
        let mut newer = alone.clone();
        newer.spec_version = 2;
        assert!(answer(newer).contains("spec version 2, newer than this driver's 1"));
        part.requires = vec!["frames.av1".into()];
        let of = format!("it requires frames.av1 for part {}, which", part.path);
        let mut parts = alone;
        parts.parts.push(part);
        assert!(answer(parts).starts_with(&of));
    }
}

#[test]
fn a_description_is_measured_before_it_is_decoded() {
    use crate::wire::codec::{MAX_DESCRIPTION_BYTES, MAX_DESCRIPTION_ENTRIES};
    let field = |tag: u32, body: &[u8]| {
        let mut out = Vec::new();
        prost::encoding::encode_key(tag, prost::encoding::WireType::LengthDelimited, &mut out);
        prost::encoding::encode_varint(body.len() as u64, &mut out);
        out.extend_from_slice(body);
        out
    };
    let reply = |description: &[u8]| {
        let mut out = vec![0x08, 1, 0x10, 1, 0x28, 1];
        out.extend(field(20, &field(6, description)));
        Bytes::from(out)
    };
    let over = |description: &[u8], why: &str| {
        let err = read_every_way(reply(description)).expect_err(why);
        assert!(err.to_string().contains(why), "{err}");
    };
    let entries = "more than 65536 parts";
    over(&field(1, &[]).repeat(MAX_DESCRIPTION_ENTRIES + 1), entries);
    let known = crate::wire::version::PAIR_REPLIES.as_bytes();
    over(
        &field(8, known).repeat(MAX_DESCRIPTION_ENTRIES + 1),
        entries,
    );
    // Two parts, each with half of them: a command's fields, a part's names and attributes.
    let half = MAX_DESCRIPTION_ENTRIES / 2;
    for inner in [
        field(13, &field(2, &[]).repeat(half)),
        field(9, &[]).repeat(half),
        field(14, &[]).repeat(half),
    ] {
        over(&field(1, &inner).repeat(2), entries);
    }
    over(
        &field(900, &vec![0; MAX_DESCRIPTION_BYTES]),
        "bytes (at most 16777216)",
    );
    // Protobuf merges a description sent in pieces, so the pieces count together.
    let piece = field(20, &field(6, &field(1, &[]).repeat(half)));
    let mut pieces = vec![0x08, 1, 0x10, 1, 0x28, 1];
    pieces.extend(piece.repeat(3));
    let err = read_every_way(Bytes::from(pieces)).expect_err("in pieces");
    assert!(err.to_string().contains(entries), "{err}");
    // A field no message here defines is not counted, however often it comes.
    let later = field(900, &[]).repeat(MAX_DESCRIPTION_ENTRIES + 1);
    assert!(read_every_way(reply(&later)).is_ok());
}
