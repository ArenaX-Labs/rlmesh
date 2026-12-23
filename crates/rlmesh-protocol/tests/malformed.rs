use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Debug;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;

use bytes::Bytes;
use prost::encoding::encode_varint;
use rlmesh_protocol::crypto::handshake::IkResponder;
use rlmesh_protocol::crypto::sealed::{KindSet, SealReceiver, Security as Sealing};
use rlmesh_protocol::crypto::signed::SignedReceiver;
use rlmesh_protocol::crypto::{Key, Rng, RngError, StaticKeypair};
use rlmesh_protocol::datagram;
use rlmesh_protocol::segments::SegmentBuf;
use rlmesh_protocol::wire::codec;
use rlmesh_protocol::wire::{
    ChannelId, CtlError, CtlStatus, DeviceView, EstopSignal, IssuedKey, KeyBytes, KeyDelivery,
    KeyPurpose, LeaseToken, PairInfo, PairNonce, PairReply, PairRequest, PairStep, ParticipantId,
    Security, ViewReply, WireError,
};
use serde_json::Value;

const MUTATIONS: usize = 3000;
const COSTLY_MUTATIONS: usize = 200;

struct Mutator(u64);

impl Mutator {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        usize::try_from(self.next() % u64::try_from(n).expect("n")).expect("below n")
    }

    fn byte(&mut self) -> u8 {
        self.next().to_le_bytes()[0]
    }

    fn mutate(&mut self, valid: &[u8]) -> Vec<u8> {
        let mut bytes = valid.to_vec();
        for _ in 0..1 + self.below(3) {
            if bytes.is_empty() {
                bytes.push(self.byte());
                continue;
            }
            let at = self.below(bytes.len());
            match self.below(7) {
                0 => bytes[at] ^= 1 << self.below(8),
                1 => bytes[at] = self.byte(),
                2 => bytes.insert(at, self.byte()),
                3 => {
                    bytes.remove(at);
                }
                4 => self.edit_length(&mut bytes),
                5 => {
                    if let Some(edited) = self.edit_value(&bytes, 0) {
                        bytes = edited;
                    }
                }
                _ => {
                    let run = 1 + self.below(64);
                    let fill = self.byte();
                    bytes.extend(std::iter::repeat_n(fill, run));
                }
            }
        }
        bytes
    }

    fn edit_length(&mut self, bytes: &mut Vec<u8>) {
        let mut found = Vec::new();
        lengths(bytes, 0, 0, &mut found);
        if found.is_empty() {
            let at = self.below(bytes.len());
            bytes[at] ^= 0x80;
            return;
        }
        let (at, width, len) = found[self.below(found.len())];
        let len = match self.below(6) {
            0 => len + 1,
            1 => len.saturating_sub(1),
            2 => 0,
            3 => len + 1 + self.next() % 300,
            4 => u64::from(u32::MAX),
            _ => u64::MAX,
        };
        let mut varint = Vec::new();
        encode_varint(len, &mut varint);
        bytes.splice(at..at + width, varint);
    }

    fn edit_value(&mut self, buf: &[u8], depth: u32) -> Option<Vec<u8>> {
        let fields = fields(buf)?;
        if fields.is_empty() {
            return None;
        }
        let pick = self.below(fields.len());
        let mut out = Vec::new();
        for (i, (key, value)) in fields.into_iter().enumerate() {
            encode_varint(key, &mut out);
            match value {
                Field::Varint(_) if i == pick => {
                    let edge = EDGES[self.below(EDGES.len())];
                    encode_varint(edge, &mut out);
                }
                Field::Varint(v) => encode_varint(v, &mut out),
                Field::Fixed(raw) => out.extend_from_slice(raw),
                Field::Bytes { body, .. } => {
                    let body = (i == pick && depth < 4)
                        .then(|| self.edit_value(body, depth + 1))
                        .flatten()
                        .unwrap_or_else(|| body.to_vec());
                    encode_varint(u64::try_from(body.len()).expect("len"), &mut out);
                    out.extend_from_slice(&body);
                }
            }
        }
        Some(out)
    }
}

const EDGES: [u64; 12] = [
    0,
    1,
    0x7f,
    0x80,
    0xffff,
    0x1_0000,
    0xffff_ffff,
    0x1_0000_0000,
    0x7fff_ffff_ffff_ffff,
    0x8000_0000_0000_0000,
    0xffff_ffff_8000_0000,
    u64::MAX,
];

enum Field<'a> {
    Varint(u64),
    Fixed(&'a [u8]),
    Bytes {
        length_at: usize,
        body_at: usize,
        body: &'a [u8],
    },
}

fn varint(buf: &[u8], at: &mut usize) -> Option<u64> {
    let mut value = 0_u64;
    for shift in (0..64).step_by(7) {
        let b = *buf.get(*at)?;
        *at += 1;
        value |= u64::from(b & 0x7f) << shift;
        if b < 0x80 {
            return Some(value);
        }
    }
    None
}

fn fields(buf: &[u8]) -> Option<Vec<(u64, Field<'_>)>> {
    let mut out = Vec::new();
    let mut at = 0;
    while at < buf.len() {
        let key = varint(buf, &mut at)?;
        let value = match key & 7 {
            0 => Field::Varint(varint(buf, &mut at)?),
            1 | 5 => {
                let width = if key & 7 == 1 { 8 } else { 4 };
                let raw = buf.get(at..at + width)?;
                at += width;
                Field::Fixed(raw)
            }
            2 => {
                let length_at = at;
                let len = usize::try_from(varint(buf, &mut at)?).ok()?;
                let body_at = at;
                let body = buf.get(at..at.checked_add(len)?)?;
                at += len;
                Field::Bytes {
                    length_at,
                    body_at,
                    body,
                }
            }
            _ => return None,
        };
        out.push((key, value));
    }
    Some(out)
}

fn lengths(buf: &[u8], base: usize, depth: u32, out: &mut Vec<(usize, usize, u64)>) {
    for (_, value) in fields(buf).unwrap_or_default() {
        if let Field::Bytes {
            length_at,
            body_at,
            body,
        } = value
        {
            let len = u64::try_from(body.len()).expect("len");
            out.push((base + length_at, body_at - length_at, len));
            if depth < 4 {
                lengths(body, base + body_at, depth + 1, out);
            }
        }
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex"))
        .collect()
}

fn why(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_string()))
        .unwrap_or_default()
}

type Check<'a> = Box<dyn FnMut(&[u8]) -> bool + 'a>;

struct Target<'a> {
    name: &'static str,
    valid: Vec<Vec<u8>>,
    others: Vec<Vec<u8>>,
    mutations: usize,
    check: Check<'a>,
}

fn target<'a>(
    name: &'static str,
    valid: Vec<Vec<u8>>,
    check: impl FnMut(&[u8]) -> bool + 'a,
) -> Target<'a> {
    Target {
        name,
        valid,
        others: Vec::new(),
        mutations: MUTATIONS,
        check: Box::new(check),
    }
}

impl Target<'_> {
    fn costly(mut self) -> Self {
        self.mutations = COSTLY_MUTATIONS;
        self
    }

    fn hammer(mut self, seed: u64) -> Result<(), String> {
        let name = self.name;
        let check = &mut self.check;
        let mut run = |input: &[u8]| {
            catch_unwind(AssertUnwindSafe(|| check(input))).map_err(|payload| {
                format!("{name} panicked on [{}]: {}", hex(input), why(&*payload))
            })
        };
        for valid in &self.valid {
            if !run(valid)? {
                return Err(format!("{name} refuses its valid input {}", hex(valid)));
            }
            for len in 0..valid.len() {
                run(&valid[..len])?;
            }
        }
        for other in &self.others {
            run(other)?;
        }
        let mut mutator = Mutator(seed);
        for i in 0..self.mutations {
            let input = mutator.mutate(&self.valid[i % self.valid.len()]);
            run(&input)?;
        }
        Ok(())
    }
}

fn codec<T: PartialEq + Debug>(
    decode: impl Fn(&[u8]) -> Result<T, WireError>,
    encode: impl Fn(&T) -> Vec<u8>,
) -> impl FnMut(&[u8]) -> bool {
    move |input| {
        let Ok(first) = decode(input) else {
            return false;
        };
        let bytes = encode(&first);
        let second = decode(&bytes)
            .unwrap_or_else(|e| panic!("its re-encoding {} is refused: {e}", hex(&bytes)));
        assert!(
            second == first || encode(&second) == bytes,
            "it decodes as {first:?} and re-decodes as {second:?}"
        );
        true
    }
}

fn shared<T>(decode: fn(Bytes) -> Result<T, WireError>) -> impl Fn(&[u8]) -> Result<T, WireError> {
    move |input| decode(Bytes::copy_from_slice(input))
}

fn segmented<T: PartialEq + Debug>(
    whole: fn(Bytes) -> Result<T, WireError>,
    decode: impl Fn(SegmentBuf<'_>) -> Result<T, WireError>,
) -> impl Fn(&[u8]) -> Result<T, WireError> {
    move |input| {
        let want = whole(Bytes::copy_from_slice(input));
        let len = input.len();
        for cuts in [
            vec![],
            vec![0],
            vec![1.min(len)],
            vec![len / 2],
            vec![len / 3, len / 3, 2 * len / 3, len],
            (0..=len.min(48)).collect(),
        ] {
            let mut segments = Vec::new();
            let mut at = 0;
            for cut in cuts.iter().copied() {
                segments.push(&input[at..cut]);
                at = cut;
            }
            segments.push(&input[at..]);
            let got = decode(SegmentBuf::new(&segments));
            assert_eq!(
                format!("{got:?}"),
                format!("{want:?}"),
                "cut at {cuts:?} it does not decode as it does in one buffer"
            );
        }
        want
    }
}

fn stored() -> BTreeMap<String, Vec<Vec<u8>>> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/vectors/wire");
    let mut by_message: BTreeMap<String, Vec<Vec<u8>>> = BTreeMap::new();
    for entry in std::fs::read_dir(dir).expect("the wire vectors") {
        let text = std::fs::read_to_string(entry.expect("an entry").path()).expect("a vector file");
        for line in text.lines() {
            let (name, bytes) = line.split_once(' ').expect("`name#n hex`");
            let (message, _) = name.split_once('#').expect("`name#n`");
            by_message
                .entry(message.to_string())
                .or_default()
                .push(unhex(bytes));
        }
    }
    by_message
}

fn crypto() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/vectors/crypto.json");
    serde_json::from_str(&std::fs::read_to_string(path).expect("crypto.json")).expect("json")
}

fn hexed(v: &Value) -> Vec<u8> {
    unhex(v.as_str().expect("a hex string"))
}

fn key32(v: &Value) -> [u8; 32] {
    hexed(v).try_into().expect("32 bytes")
}

fn int(v: &Value) -> u64 {
    v.as_u64().expect("an integer")
}

fn refusal(status: CtlStatus) -> CtlError {
    CtlError::new(status, "not now")
}

fn key_delivery() -> KeyDelivery {
    let key = |key_id: u32, purpose, security, sender: Option<&str>| IssuedKey {
        key_id,
        purpose,
        sender: sender.map(|s| ParticipantId::new(s).expect("an id")),
        robot: Some(ParticipantId::new("ur10e").expect("an id")),
        channels: vec![ChannelId(1), ChannelId(300)],
        token: LeaseToken(70_000),
        version: 2,
        key: KeyBytes([7; 32]),
        send: key_id.is_multiple_of(2),
        security,
        generation: 3,
    };
    KeyDelivery {
        keys: vec![
            key(1, KeyPurpose::Command, Security::Mac, Some("policy")),
            key(2, KeyPurpose::Stream, Security::Seal, None),
        ],
        retire_through: vec![1, u32::MAX],
    }
}

const ENV: u8 = 20;
const MODEL: u8 = 21;

/// `messages` as the `arm` of a pair request with id 5, or of the last reply to it.
fn carried(head: &[u8], arm: u8, messages: Vec<Vec<u8>>) -> Vec<Vec<u8>> {
    messages
        .into_iter()
        .map(|message| [head, &field(arm, &message)].concat())
        .collect()
}

fn field(number: u8, message: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    encode_varint(u64::from(number) << 3 | 2, &mut out);
    encode_varint(u64::try_from(message.len()).expect("len"), &mut out);
    out.extend_from_slice(message);
    out
}

fn in_request(arm: u8, messages: Vec<Vec<u8>>) -> Vec<Vec<u8>> {
    carried(&[0x08, 5], arm, messages)
}

fn in_reply(arm: u8, messages: Vec<Vec<u8>>) -> Vec<Vec<u8>> {
    carried(&[0x08, 5, 0x10, 1, 0x28, 1], arm, messages)
}

#[test]
fn every_decoder_refuses_or_round_trips_any_mangling_of_a_valid_message() {
    let mut stored = stored();
    let mut used = BTreeSet::new();
    let mut take = |names: &[&str]| -> Vec<Vec<u8>> {
        names
            .iter()
            .flat_map(|name| {
                used.insert((*name).to_string());
                stored
                    .get(*name)
                    .unwrap_or_else(|| panic!("no vector {name}"))
                    .clone()
            })
            .collect()
    };
    let unauthenticated = codec::encode_view_reply(&ViewReply {
        result: Err(refusal(CtlStatus::Unauthenticated)),
        view: None,
        leases: Vec::new(),
        request_id: 0,
        keys: Vec::new(),
    });
    let mut held_view = DeviceView::empty(ParticipantId::new("x").expect("an id"));
    let mut held_lean = held_view.clone();
    let mut held_reply = held_view.clone();
    let targets = vec![
        target(
            "decode_request",
            take(&["request"]),
            codec(codec::decode_request, codec::encode_request),
        ),
        target(
            "decode_reply",
            take(&["reply"]),
            codec(codec::decode_reply, codec::encode_reply),
        ),
        target(
            "decode_view_reply",
            take(&["reply", "view_reply"]),
            codec(codec::decode_view_reply, codec::encode_view_reply),
        ),
        target(
            "decode_view_reply_into",
            take(&["reply", "view_reply"]),
            |input| codec::decode_view_reply_into(input, &mut held_reply, false).is_ok(),
        ),
        target("decode_unauthenticated", vec![unauthenticated], |input| {
            codec::decode_unauthenticated(input).is_some()
        }),
        target(
            "decode_state",
            take(&["state"]),
            codec(codec::decode_state, codec::encode_state),
        ),
        target(
            "decode_binding",
            take(&["binding", "binding_chunk"]),
            codec(codec::decode_binding, codec::encode_binding),
        ),
        target(
            "decode_handshake_request",
            take(&["handshake_request"]),
            codec(
                codec::decode_handshake_request,
                codec::encode_handshake_request,
            ),
        ),
        target(
            "decode_handshake_reply",
            take(&["handshake_reply", "handshake_refusal"]),
            codec(codec::decode_handshake_reply, codec::encode_handshake_reply),
        ),
        target(
            "decode_handshake_accept",
            take(&["handshake_accept", "handshake_accept_datagram"]),
            codec(
                codec::decode_handshake_accept,
                codec::encode_handshake_accept,
            ),
        ),
        target(
            "decode_heartbeat",
            take(&["heartbeat", "heartbeat_timing"]),
            codec(codec::decode_heartbeat, codec::encode_heartbeat),
        ),
        target(
            "decode_echo",
            take(&["echo"]),
            codec(codec::decode_echo, codec::encode_echo),
        ),
        target(
            "decode_report",
            take(&["report"]),
            codec(codec::decode_report, codec::encode_report),
        ),
        target(
            "decode_health",
            take(&["health", "health_datagram"]),
            codec(codec::decode_health, codec::encode_health),
        ),
        target(
            "decode_history_query",
            take(&["history_query"]),
            codec(codec::decode_history_query, codec::encode_history_query),
        ),
        target(
            "decode_view",
            take(&["view", "view_datagram"]),
            codec(codec::decode_view, codec::encode_view),
        ),
        target(
            "decode_view_into",
            take(&["view", "view_datagram"]),
            |input| {
                if codec::decode_view_into(input, &mut held_view, true).is_err() {
                    return false;
                }
                let again =
                    codec::decode_view(&codec::encode_view(&held_view)).expect("re-decodes");
                assert_eq!(again, held_view);
                true
            },
        ),
        target(
            "decode_view_into without parts",
            take(&["view", "view_datagram"]),
            |input| codec::decode_view_into(input, &mut held_lean, false).is_ok(),
        ),
        target(
            "decode_channel_handshake",
            take(&["channel_handshake"]),
            codec(
                codec::decode_channel_handshake,
                codec::encode_channel_handshake,
            ),
        ),
        target(
            "decode_channel_accept",
            take(&["channel_accept"]),
            codec(codec::decode_channel_accept, codec::encode_channel_accept),
        ),
        target(
            "decode_channel_request",
            take(&["channel_request"]),
            codec(
                shared(codec::decode_channel_request),
                codec::encode_channel_request,
            ),
        ),
        target(
            "decode_channel_reply",
            take(&["channel_reply"])
                .into_iter()
                .filter(|bytes| {
                    let read = codec::decode_channel_reply(bytes.as_slice());
                    !matches!(read, Err(WireError::Newer(_)))
                })
                .collect(),
            codec(
                shared(codec::decode_channel_reply),
                codec::encode_channel_reply,
            ),
        ),
        target(
            "decode_channel_request of an env's operation",
            in_request(
                ENV,
                take(&["lockstep_step"])
                    .iter()
                    .map(|step| field(2, step))
                    .chain(take(&["lockstep_request"]))
                    .collect(),
            ),
            codec(
                shared(codec::decode_channel_request),
                codec::encode_channel_request,
            ),
        ),
        target(
            "decode_channel_request of a model's operation",
            in_request(MODEL, take(&["model_request"])),
            codec(
                shared(codec::decode_channel_request),
                codec::encode_channel_request,
            ),
        ),
        target(
            "decode_channel_request in segments",
            in_request(MODEL, take(&["model_request"])),
            codec(
                segmented(codec::decode_channel_request, |buf| {
                    codec::decode_channel_request(buf)
                }),
                codec::encode_channel_request,
            ),
        ),
        target(
            "decode_channel_reply of an env's answer",
            in_reply(
                ENV,
                take(&["lockstep_reply"])
                    .iter()
                    .map(|reply| field(2, reply))
                    .chain(take(&["lockstep_response"]))
                    .collect(),
            ),
            codec(
                shared(codec::decode_channel_reply),
                codec::encode_channel_reply,
            ),
        ),
        target(
            "decode_channel_reply of a model's answer",
            in_reply(MODEL, take(&["model_reply"])),
            codec(
                shared(codec::decode_channel_reply),
                codec::encode_channel_reply,
            ),
        ),
        target(
            "decode_channel_reply in segments",
            in_reply(ENV, take(&["lockstep_response"])),
            codec(
                segmented(codec::decode_channel_reply, |buf| {
                    codec::decode_channel_reply(buf)
                }),
                codec::encode_channel_reply,
            ),
        ),
        target(
            "decode_sample",
            take(&["sample"]),
            codec(shared(codec::decode_sample), |s| {
                codec::encode_sample(s).to_vec()
            }),
        ),
        target(
            "decode_batch",
            take(&["batch"]),
            codec(shared(codec::decode_batch), |b| {
                codec::encode_batch(b).expect("re-encodes").to_vec()
            }),
        ),
        target(
            "decode_chunk",
            take(&["chunk"]),
            codec(shared(codec::decode_chunk), |c| {
                codec::encode_chunk(c).expect("re-encodes").to_vec()
            }),
        ),
        target(
            "decode_estop_signal",
            vec![codec::encode_estop_signal(&EstopSignal {
                reason: "red button".into(),
                sent_ns: -5,
            })],
            codec(codec::decode_estop_signal, codec::encode_estop_signal),
        ),
        target(
            "decode_key_delivery",
            vec![codec::encode_key_delivery(&key_delivery())],
            codec(codec::decode_key_delivery, codec::encode_key_delivery),
        ),
        target(
            "decode_pair_request",
            [
                PairStep::Xx1(vec![1; 32]),
                PairStep::Xx3(vec![2; 64]),
                PairStep::Sealed(vec![3; 40]),
            ]
            .into_iter()
            .map(|step| {
                codec::encode_pair_request(&PairRequest {
                    exchange: [9; 16],
                    step,
                })
            })
            .collect(),
            codec(codec::decode_pair_request, codec::encode_pair_request),
        ),
        target(
            "decode_pair_reply",
            [
                PairReply::Xx2(vec![1; 48]),
                PairReply::Sealed(vec![2; 40]),
                PairReply::Error(refusal(CtlStatus::LeaseBusy)),
            ]
            .iter()
            .map(codec::encode_pair_reply)
            .collect(),
            codec(codec::decode_pair_reply, codec::encode_pair_reply),
        ),
        target(
            "decode_pair_commit",
            vec![codec::encode_pair_commit(&[4; 32])],
            codec(codec::decode_pair_commit, codec::encode_pair_commit),
        ),
        target(
            "decode_pair_nonce",
            vec![codec::encode_pair_nonce(&PairNonce {
                ni: [5; 32],
                name: "laptop".into(),
                kind: "machine".into(),
            })],
            codec(codec::decode_pair_nonce, codec::encode_pair_nonce),
        ),
        target(
            "decode_pair_reveal",
            vec![codec::encode_pair_reveal(&[6; 32])],
            codec(codec::decode_pair_reveal, codec::encode_pair_reveal),
        ),
        target(
            "decode_pair_result",
            [
                Ok(PairInfo {
                    device: "laptop".into(),
                    host_key: [8; 32],
                    host_id: "rlm-3f9a2c".into(),
                    addresses: vec!["10.0.0.5:7447".into()],
                }),
                Err(refusal(CtlStatus::Expired)),
            ]
            .iter()
            .map(codec::encode_pair_result)
            .collect(),
            codec(codec::decode_pair_result, codec::encode_pair_result),
        ),
    ];
    let unused: Vec<_> = stored.keys().filter(|name| !used.contains(*name)).collect();
    assert!(unused.is_empty(), "no decoder takes the stored {unused:?}");
    let everything: Vec<Vec<u8>> = std::mem::take(&mut stored)
        .into_values()
        .flatten()
        .collect();
    let mut failures = Vec::new();
    for (seed, mut target) in (1_u64..).zip(targets) {
        target.others.clone_from(&everything);
        if let Err(failure) = target.hammer(0x9E37_79B9_7F4A_7C15 ^ seed) {
            failures.push(failure);
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

struct Repeat([u8; 32]);

impl Rng for Repeat {
    fn fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), RngError> {
        for (b, k) in dest.iter_mut().zip(self.0.iter().cycle()) {
            *b = *k;
        }
        Ok(())
    }
}

#[test]
fn a_mangled_frame_never_opens_or_verifies_and_never_panics() {
    let v = crypto();
    let mut targets = Vec::new();
    for sealed in v["sealed"].as_array().expect("sealed vectors") {
        let message = hexed(&sealed["message"]);
        let key_id = u32::try_from(int(&sealed["key_id"])).expect("u32");
        let key = key32(&sealed["key"]);
        let security = if sealed["security"] == "seal" {
            Sealing::Seal
        } else {
            Sealing::Mac
        };
        let keyexpr = sealed["keyexpr"].as_str().expect("a keyexpr").to_string();
        let original = message.clone();
        targets.push(target("SealReceiver::open", vec![message], move |input| {
            let mut rx = SealReceiver::new(key_id, Key::from_bytes(key), KindSet::ALL, security);
            let mut msg = input.to_vec();
            let opened = rx.open(&keyexpr, &mut msg).is_ok();
            assert!(!opened || input == original, "a changed frame opened");
            opened
        }));
    }
    let probe = hexed(&v["sealed"][2]["datagram"]["bytes"]);
    let mut largest = probe.clone();
    largest.resize(datagram::MAX_DATAGRAM, 0);
    targets.push(target(
        "datagram::Header::parse",
        vec![probe, largest],
        |input| {
            let Ok((header, payload)) = datagram::Header::parse(input) else {
                return false;
            };
            assert_eq!(header.frame(payload).as_deref(), Some(input));
            true
        },
    ));
    let s = &v["signed"];
    let (public, instance) = (key32(&s["public"]), int(&s["host_instance"]));
    let keyexpr = s["keyexpr"].as_str().expect("a keyexpr").to_string();
    let signed = hexed(&s["message"]);
    let original = signed.clone();
    targets.push(
        target("SignedReceiver::verify", vec![signed], move |input| {
            let mut rx = SignedReceiver::new(&public, instance).expect("a receiver");
            let verified = rx.verify(&keyexpr, input).is_ok();
            assert!(!verified || input == original, "a changed frame verified");
            verified
        })
        .costly(),
    );
    let ik = &v["ik"];
    let host = StaticKeypair::from_private(&mut key32(&ik["host_static_private"]));
    let ephemeral = key32(&ik["host_ephemeral_private"]);
    let prologue = hexed(&ik["prologue"]);
    let msg1 = hexed(&ik["msg1"]);
    let original = msg1.clone();
    targets.push(
        target("IkResponder::read_request", vec![msg1], move |input| {
            let read =
                IkResponder::read_request(&mut Repeat(ephemeral), &host, &prologue, input).is_ok();
            assert!(!read || input == original, "a changed msg 1 was read");
            read
        })
        .costly(),
    );
    let mut failures = Vec::new();
    for (seed, target) in (100_u64..).zip(targets) {
        if let Err(failure) = target.hammer(0x2545_F491_4F6C_DD1D ^ seed) {
            failures.push(failure);
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
