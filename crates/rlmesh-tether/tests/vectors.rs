use std::path::PathBuf;

use rlmesh_tether::cobs::{self, DecodeError, Decoder};
use rlmesh_tether::crc;
use rlmesh_tether::frame::{self, Frame, FrameError, MAX_PAYLOAD};
use rlmesh_tether::msg::{MsgError, Receiver};
use rlmesh_tether::provision::{
    self, Addresses, DeviceInfo, MAX_ADDRESS, MAX_ID, Prov, Provision, device_flags, status,
};
use serde_json::{Map, Value, json};

const REGENERATE: &str = "RLMESH_REGENERATE_TETHER_VECTORS";

fn path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/vectors.json")
}

fn load() -> Value {
    let text = std::fs::read_to_string(path()).expect("read tests/vectors.json");
    serde_json::from_str(&text).expect("valid JSON")
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex(v: &Value) -> Vec<u8> {
    let s = v.as_str().expect("a hex string");
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex"))
        .collect()
}

fn int<T: TryFrom<u64>>(v: &Value) -> T {
    let n = v.as_u64().expect("an integer");
    T::try_from(n).ok().expect("in range")
}

fn text(v: &Value) -> &str {
    v.as_str().expect("a string")
}

fn letters(n: usize) -> Vec<u8> {
    (0..n).map(|i| b'a' + (i % 26) as u8).collect()
}

fn nonzero(n: usize) -> Vec<u8> {
    (0..n).map(|i| (i % 255 + 1) as u8).collect()
}

fn encode(src: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    cobs::encode(&[src], |b| out.push(b));
    out
}

fn receiver_for(ty: u8) -> Receiver {
    if ty & 0x80 == 0 {
        Receiver::Bridge
    } else {
        Receiver::Board
    }
}

fn receiver_name(r: Receiver) -> &'static str {
    match r {
        Receiver::Bridge => "bridge",
        Receiver::Board => "board",
    }
}

fn receiver_from(v: &Value) -> Receiver {
    match text(v) {
        "bridge" => Receiver::Bridge,
        "board" => Receiver::Board,
        other => panic!("unknown receiver {other}"),
    }
}

fn msg_error_name(e: MsgError) -> &'static str {
    match e {
        MsgError::UnknownType => "unknown_type",
        MsgError::Magic => "magic",
        MsgError::Version(_) => "version",
        MsgError::Length => "length",
        MsgError::Reserved => "reserved",
        MsgError::Range => "range",
        MsgError::Direction => "direction",
        MsgError::Utf8 => "utf8",
    }
}

fn msg_error_json(e: MsgError) -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("error".into(), json!(msg_error_name(e)));
    if let MsgError::Version(v) = e {
        m.insert("version".into(), json!(v));
    }
    m
}

fn crc_cases() -> Vec<Value> {
    let cases: &[(&str, Vec<u8>)] = &[
        ("empty", vec![]),
        ("catalogue check \"123456789\"", b"123456789".to_vec()),
        ("one zero byte", vec![0]),
        ("256 bytes 0x00..0xFF", (0..=255).collect()),
    ];
    cases
        .iter()
        .map(|(name, data)| {
            json!({
                "name": name,
                "data": hex(data),
                "crc16": crc::crc16(data),
                "crc32": crc::crc32(data),
            })
        })
        .collect()
}

fn cobs_encode_cases() -> Vec<Value> {
    let mut zero_after_block = nonzero(254);
    zero_after_block.push(0);
    let mut block_after_zero = vec![0];
    block_after_zero.extend(nonzero(254));
    let mut two_blocks = nonzero(254);
    two_blocks.extend(nonzero(254));
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("empty", vec![]),
        ("one zero", vec![0]),
        ("all zeros", vec![0; 5]),
        ("leading zero", vec![0, 0x11, 0x22]),
        ("trailing zeros", vec![0x11, 0, 0, 0]),
        ("zero in the middle", vec![0x11, 0x22, 0, 0x33]),
        ("no zeros", vec![0x11, 0x22, 0x33, 0x44]),
        ("run of 253", nonzero(253)),
        ("run of 254 ends exactly at a block", nonzero(254)),
        ("run of 255", nonzero(255)),
        ("a zero after a 254 block", zero_after_block),
        ("a 254 block after a zero", block_after_zero),
        ("two 254 blocks", two_blocks),
    ];
    cases
        .into_iter()
        .map(|(name, decoded)| {
            let encoded = encode(&decoded);
            assert!(encoded.len() <= decoded.len() + decoded.len() / 254 + 1);
            assert!(!encoded.contains(&0), "{name}");
            json!({ "name": name, "decoded": hex(&decoded), "encoded": hex(&encoded) })
        })
        .collect()
}

type Decoded = Result<Vec<u8>, DecodeError>;

fn decode_stream_n<const N: usize>(wire: &[u8]) -> Vec<Decoded> {
    let mut d = Decoder::<N>::new();
    wire.iter()
        .filter_map(|&b| d.push(b).map(|r| r.map(<[u8]>::to_vec)))
        .collect()
}

fn decode_stream(wire: &[u8], rx_max: usize) -> Vec<Decoded> {
    match rx_max {
        16 => decode_stream_n::<16>(wire),
        64 => decode_stream_n::<64>(wire),
        254 => decode_stream_n::<254>(wire),
        256 => decode_stream_n::<256>(wire),
        512 => decode_stream_n::<512>(wire),
        _ => panic!("no decoder for rx_max {rx_max}"),
    }
}

fn decode_error_name(e: DecodeError) -> &'static str {
    match e {
        DecodeError::Overflow => "overflow",
        DecodeError::Truncated => "truncated",
    }
}

fn cobs_result_json(r: &Decoded) -> Value {
    match r {
        Ok(bytes) => json!({ "ok": hex(bytes) }),
        Err(e) => json!({ "error": decode_error_name(*e) }),
    }
}

fn frame_result_json(r: &Decoded) -> Value {
    match r {
        Ok(bytes) => match Frame::parse(bytes) {
            Ok(f) => json!({ "frame": { "type": f.ty, "seq": f.seq, "payload": hex(f.payload) } }),
            Err(FrameError::Size) => json!({ "error": "size" }),
            Err(FrameError::Crc) => json!({ "error": "crc" }),
        },
        Err(e) => json!({ "error": decode_error_name(*e) }),
    }
}

fn cat(parts: &[&[u8]]) -> Vec<u8> {
    parts.concat()
}

fn cobs_decode_cases() -> Vec<Value> {
    let block = encode(&nonzero(254));
    let two = encode(&[nonzero(254), nonzero(254)].concat());
    let mut sixteen_then_zero = nonzero(16);
    sixteen_then_zero.push(0);
    let cases: Vec<(&str, usize, Vec<u8>)> = vec![
        (
            "a 254 block, pinned form (no code byte after it)",
            256,
            cat(&[&block, &[0]]),
        ),
        (
            "a 254 block, trailing 0x01 variant",
            256,
            cat(&[&block, &[0x01, 0]]),
        ),
        (
            "a 254 block, pinned form, at exactly rx_max 254",
            254,
            cat(&[&block, &[0]]),
        ),
        (
            "a 254 block, trailing 0x01 variant, at exactly rx_max 254",
            254,
            cat(&[&block, &[0x01, 0]]),
        ),
        (
            "two 254 blocks, trailing 0x01 variant",
            512,
            cat(&[&two, &[0x01, 0]]),
        ),
        (
            "empty frames between delimiters are skipped",
            256,
            vec![0, 0, 0x03, 0x11, 0x22, 0, 0],
        ),
        (
            "a lone code byte decodes to an empty frame",
            256,
            vec![0x01, 0],
        ),
        ("all zeros", 256, cat(&[&encode(&[0; 5]), &[0]])),
        (
            "a truncated block, then a good frame",
            256,
            vec![0x05, 0xAA, 0xBB, 0, 0x03, 0x11, 0x22, 0],
        ),
        (
            "rx_max decoded bytes fit",
            16,
            cat(&[&encode(&nonzero(16)), &[0]]),
        ),
        (
            "one byte over rx_max overflows, then a good frame",
            16,
            cat(&[&encode(&nonzero(17)), &[0, 0x02, 0x09, 0]]),
        ),
        (
            "an implied zero over rx_max overflows (decoded bytes count)",
            16,
            cat(&[&encode(&sixteen_then_zero), &[0, 0x02, 0x09, 0]]),
        ),
        (
            "257 decoded bytes overflow a 256 buffer, then a good frame",
            256,
            cat(&[&encode(&nonzero(257)), &[0, 0x02, 0x09, 0]]),
        ),
        (
            "overflow and truncation in one frame: overflow wins",
            16,
            cat(&[&[0x20], &nonzero(20), &[0, 0x02, 0x09, 0]]),
        ),
        (
            "an unterminated frame yields nothing yet",
            256,
            vec![0x03, 0x11, 0x22],
        ),
    ];
    cases
        .into_iter()
        .map(|(name, rx_max, wire)| {
            let results: Vec<Value> = decode_stream(&wire, rx_max)
                .iter()
                .map(cobs_result_json)
                .collect();
            json!({ "name": name, "rx_max": rx_max, "wire": hex(&wire), "results": results })
        })
        .collect()
}

fn raw(ty: u8, seq: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    frame::write(ty, seq, &[payload], |b| out.push(b));
    out
}

fn frame_cases() -> Vec<Value> {
    let ping = raw(0x85, 1, &[3]);
    let decoded = |w: &[u8]| decode_stream(w, 256).remove(0).expect("decodes");
    let mut bad_crc = decoded(&ping);
    let last = bad_crc.len() - 1;
    bad_crc[last] ^= 0x01;
    let mut bad_payload = decoded(&ping);
    bad_payload[2] ^= 0x80;
    let sixteen = raw(0x81, 0, &[1, 2, 3, 4, 5, 6, 7, 8, 2, 1, 1, 0]);
    let seventeen = raw(0x82, 2, &[0x11; 13]);
    let largest = raw(0x03, 4, &letters(MAX_PAYLOAD));
    let mut short = vec![0x85, 0];
    short.extend_from_slice(&crc::crc16(&short).to_le_bytes());
    let cases: Vec<(&str, usize, Vec<u8>)> = vec![
        ("a good frame", 256, ping.clone()),
        (
            "a bad CRC, then a good frame",
            256,
            cat(&[&encode(&bad_crc), &[0], &ping]),
        ),
        (
            "a corrupted payload byte, then a good frame",
            256,
            cat(&[&encode(&bad_payload), &[0], &ping]),
        ),
        (
            "a truncated block, then a good frame",
            256,
            cat(&[&[0x05, 0xAA, 0xBB, 0], &ping]),
        ),
        (
            "a 17-byte frame overflows rx_max 16, then a good frame",
            16,
            cat(&[&seventeen, &ping]),
        ),
        ("a 16-byte frame fits rx_max 16", 16, sixteen),
        (
            "a frame under 5 decoded bytes, then a good frame",
            256,
            cat(&[&encode(&short), &[0], &ping]),
        ),
        (
            "a lone code byte is an empty frame, then a good frame",
            256,
            cat(&[&[0x01, 0], &ping]),
        ),
        ("the largest frame (256 decoded bytes)", 256, largest),
        (
            "257 decoded bytes overflow, then a good frame",
            256,
            cat(&[&encode(&nonzero(257)), &[0], &ping]),
        ),
        (
            "line noise and empty frames, then a good frame",
            256,
            cat(&[&[0, 0, 0x37, 0x42, 0, 0], &ping]),
        ),
        (
            "a sketch's text, then a provisioning frame with its leading delimiter",
            256,
            cat(&[b"booted\r\n", &prov_wire(&Prov::GetDevice, 0)]),
        ),
    ];
    cases
        .into_iter()
        .map(|(name, rx_max, wire)| {
            let results: Vec<Value> = decode_stream(&wire, rx_max)
                .iter()
                .map(frame_result_json)
                .collect();
            json!({ "name": name, "rx_max": rx_max, "wire": hex(&wire), "results": results })
        })
        .collect()
}

fn generate() -> Value {
    json!({
        "schema": 1,
        "crc": crc_cases(),
        "cobs_encode": cobs_encode_cases(),
        "cobs_decode": cobs_decode_cases(),
        "frames": frame_cases(),
        "provision": provision_cases(),
        "provision_rejections": provision_rejection_cases(),
        "provision_write_rejections": provision_write_rejection_cases(),
    })
}

fn prov_wire(msg: &Prov<'_>, seq: u8) -> Vec<u8> {
    let mut out = Vec::new();
    provision::write(msg, seq, |b| out.push(b)).expect("writes");
    out
}

fn prov_json(m: &Prov<'_>) -> Value {
    match *m {
        Prov::GetDevice => json!({ "type": "GET_DEVICE" }),
        Prov::DeviceInfo(ref d) => json!({
            "type": "DEVICE_INFO",
            "lib_version": d.lib_version,
            "arch": d.arch,
            "flags": d.flags,
            "device_key": hex(&d.device_key),
            "host_id": hex(d.host_id),
            "name": hex(d.name),
        }),
        Prov::Provisioned { status, record_crc } => json!({
            "type": "PROVISIONED",
            "status": status,
            "record_crc": record_crc,
        }),
        Prov::Provision(ref p) => json!({
            "type": "PROVISION",
            "flags": p.flags,
            "host_key": hex(&p.host_key),
            "host_id": hex(p.host_id),
            "name": hex(p.name),
            "addresses": p.addresses.as_slice().iter().map(|a| hex(a)).collect::<Vec<_>>(),
        }),
    }
}

fn key32(v: &Value) -> [u8; 32] {
    unhex(v).try_into().expect("32 bytes")
}

fn with_prov<R>(v: &Value, f: impl FnOnce(Prov<'_>) -> R) -> R {
    match text(&v["type"]) {
        "GET_DEVICE" => f(Prov::GetDevice),
        "DEVICE_INFO" => {
            let (host_id, name) = (unhex(&v["host_id"]), unhex(&v["name"]));
            f(Prov::DeviceInfo(DeviceInfo {
                lib_version: int(&v["lib_version"]),
                arch: int(&v["arch"]),
                flags: int(&v["flags"]),
                device_key: key32(&v["device_key"]),
                host_id: &host_id,
                name: &name,
            }))
        }
        "PROVISIONED" => f(Prov::Provisioned {
            status: int(&v["status"]),
            record_crc: int(&v["record_crc"]),
        }),
        "PROVISION" => {
            let host_id = unhex(&v["host_id"]);
            let name = unhex(&v["name"]);
            let list: Vec<Vec<u8>> = v["addresses"]
                .as_array()
                .expect("addresses")
                .iter()
                .map(unhex)
                .collect();
            let refs: Vec<&[u8]> = list.iter().map(Vec::as_slice).collect();
            f(Prov::Provision(Provision {
                flags: int(&v["flags"]),
                host_key: key32(&v["host_key"]),
                host_id: &host_id,
                name: &name,
                addresses: Addresses::new(&refs).expect("at most 4"),
            }))
        }
        other => panic!("unknown provisioning type {other}"),
    }
}

fn device_info<'a>(host_id: &'a [u8], name: &'a [u8]) -> DeviceInfo<'a> {
    DeviceInfo {
        lib_version: 0x0200,
        arch: 4,
        flags: if host_id.is_empty() {
            0
        } else {
            device_flags::PROVISIONED
        },
        device_key: core::array::from_fn(|i| 0xA0 ^ i as u8),
        host_id,
        name,
    }
}

fn provision_of<'a>(host_id: &'a [u8], addresses: &[&'a [u8]]) -> Provision<'a> {
    Provision {
        flags: 0,
        host_key: core::array::from_fn(|i| 0x50 + i as u8),
        host_id,
        name: b"eye-3",
        addresses: Addresses::new(addresses).expect("at most 4"),
    }
}

fn address(len: usize) -> Vec<u8> {
    let mut a = vec![b'h'; len - 5];
    a.extend_from_slice(b":7447");
    a
}

fn provision_addresses(len: usize) -> Vec<Vec<u8>> {
    let total = len - 74 - 4;
    let base = total / 4;
    (0..4)
        .map(|i| address(base + usize::from(i < total % 4)))
        .collect()
}

fn provision_cases() -> Vec<Value> {
    let id32 = letters(MAX_ID);
    let name128 = letters(provision::MAX_NAME);
    let full = provision_addresses(252);
    let full_refs: Vec<&[u8]> = full.iter().map(Vec::as_slice).collect();
    let longest = address(MAX_ADDRESS);
    let cases: Vec<(&str, Prov<'_>, u8)> = vec![
        ("GET_DEVICE", Prov::GetDevice, 0),
        (
            "DEVICE_INFO, not provisioned",
            Prov::DeviceInfo(device_info(b"", b"")),
            0,
        ),
        (
            "DEVICE_INFO, provisioned, 32-byte host id and name",
            Prov::DeviceInfo(device_info(&id32, &id32)),
            1,
        ),
        (
            "DEVICE_INFO, a 128-byte participant id",
            Prov::DeviceInfo(device_info(b"rlm-3f9a2c", &name128)),
            2,
        ),
        (
            "PROVISION, one address",
            Prov::Provision(provision_of(b"rlm-3f9a2c", &[b"192.168.1.20:7447"])),
            0,
        ),
        (
            "PROVISION, IPv6 and a name, highest port",
            Prov::Provision(provision_of(
                b"rlm-3f9a2c",
                &[b"[fe80::1]:65532", b"robot.local:1"],
            )),
            1,
        ),
        (
            "PROVISION, a 63-byte address",
            Prov::Provision(provision_of(b"r", &[&longest])),
            2,
        ),
        (
            "PROVISION, the largest payload (252 bytes)",
            Prov::Provision(provision_of(&id32, &full_refs)),
            3,
        ),
        (
            "PROVISIONED, stored",
            Prov::Provisioned {
                status: status::STORED,
                record_crc: 0xDEAD_BEEF,
            },
            4,
        ),
        (
            "PROVISIONED, an unknown status",
            Prov::Provisioned {
                status: 9,
                record_crc: 0,
            },
            5,
        ),
    ];
    let mut buf = [0_u8; 252];
    let largest = provision::payload(&cases[7].1, &mut buf).expect("fits");
    assert_eq!(largest, 252, "the largest case is the largest payload");
    let mut cases = cases;
    for (label, name) in [
        ("PROVISION, one-byte name", &b"e"[..]),
        ("PROVISION, 128-byte name", &name128[..]),
        ("PROVISION, participant alphabet", &b"Eye_3.v2-0"[..]),
    ] {
        cases.push((
            label,
            Prov::Provision(Provision {
                name,
                ..provision_of(b"h", &[b"h:1"])
            }),
            6,
        ));
    }
    cases
        .into_iter()
        .map(|(name, m, seq)| {
            let wire = prov_wire(&m, seq);
            json!({ "name": name, "seq": seq, "msg": prov_json(&m), "wire": hex(&wire) })
        })
        .collect()
}

fn provision_payload(flags: u8, host_id: &[u8], addresses: &[&[u8]]) -> Vec<u8> {
    let mut p = vec![provision::VERSION, flags];
    p.extend((0..32).map(|i| 0x50 + i as u8));
    p.push(host_id.len() as u8);
    p.extend_from_slice(host_id);
    p.push(5);
    p.extend_from_slice(b"eye-3");
    p.push(addresses.len() as u8);
    for a in addresses {
        p.push(a.len() as u8);
        p.extend_from_slice(a);
    }
    p
}

fn device_info_payload(flags: u8, host_id: &[u8], name: &[u8]) -> Vec<u8> {
    let mut p = provision::MAGIC.to_vec();
    p.extend_from_slice(&[provision::VERSION, 0x00, 0x02, 4, flags]);
    p.extend((0..32).map(|i| 0xA0 ^ i as u8));
    p.push(host_id.len() as u8);
    p.extend_from_slice(host_id);
    p.push(name.len() as u8);
    p.extend_from_slice(name);
    p
}

fn invalid_provision_names() -> Vec<(&'static str, Vec<u8>)> {
    vec![
        ("PROVISION, an empty name", vec![]),
        ("PROVISION, a 129-byte name", letters(129)),
        ("PROVISION, a name with a slash", b"bad/name".to_vec()),
        ("PROVISION, a name with a space", b"with space".to_vec()),
        ("PROVISION, a non-UTF-8 name", vec![0xff]),
        ("PROVISION, a name with NUL", vec![0]),
        ("PROVISION, a non-ASCII name", "œil".as_bytes().to_vec()),
    ]
}

fn provision_rejection_cases() -> Vec<Value> {
    use MsgError as E;
    use Receiver::{Board, Bridge};
    use provision::ty as pt;
    let a: &[u8] = b"192.168.1.20:7447";
    let ok = provision_payload(0, b"rlm", &[a]);
    let mut short = ok.clone();
    short.pop();
    let mut long = ok.clone();
    long.push(0);
    let cases: Vec<(&str, Receiver, u8, Vec<u8>, MsgError)> = vec![
        (
            "PROVISION heard by the daemon",
            Bridge,
            pt::PROVISION,
            ok.clone(),
            E::Direction,
        ),
        (
            "DEVICE_INFO heard by the board",
            Board,
            pt::DEVICE_INFO,
            device_info_payload(0, b"", b"e"),
            E::Direction,
        ),
        (
            "an unknown daemon type",
            Board,
            0x92,
            vec![0],
            E::UnknownType,
        ),
        (
            "GET_DEVICE, the tether's magic",
            Board,
            pt::GET_DEVICE,
            b"RLMT\x01".to_vec(),
            E::Magic,
        ),
        (
            "GET_DEVICE, too short for the magic",
            Board,
            pt::GET_DEVICE,
            b"RLM".to_vec(),
            E::Magic,
        ),
        (
            "GET_DEVICE, version 1",
            Board,
            pt::GET_DEVICE,
            b"RLMP\x01".to_vec(),
            E::Version(1),
        ),
        (
            "GET_DEVICE, a byte too long",
            Board,
            pt::GET_DEVICE,
            b"RLMP\x02\x00".to_vec(),
            E::Length,
        ),
        (
            "DEVICE_INFO, version 1, checked before its length",
            Bridge,
            pt::DEVICE_INFO,
            b"RLMP\x01".to_vec(),
            E::Version(1),
        ),
        (
            "DEVICE_INFO, an invalid participant id",
            Bridge,
            pt::DEVICE_INFO,
            device_info_payload(0, b"", b"bad/name"),
            E::Range,
        ),
        (
            "DEVICE_INFO, a 129-byte name",
            Bridge,
            pt::DEVICE_INFO,
            device_info_payload(0, b"", &letters(129)),
            E::Range,
        ),
        (
            "DEVICE_INFO, a 33-byte host id",
            Bridge,
            pt::DEVICE_INFO,
            device_info_payload(1, &letters(33), b"e"),
            E::Range,
        ),
        (
            "DEVICE_INFO, a reserved flag",
            Bridge,
            pt::DEVICE_INFO,
            device_info_payload(2, b"", b"e"),
            E::Reserved,
        ),
        (
            "DEVICE_INFO, a non-UTF-8 name",
            Bridge,
            pt::DEVICE_INFO,
            device_info_payload(0, b"", &[0xFF]),
            E::Range,
        ),
        (
            "DEVICE_INFO, cut inside the key",
            Bridge,
            pt::DEVICE_INFO,
            device_info_payload(0, b"", b"e")[..30].to_vec(),
            E::Length,
        ),
        (
            "PROVISIONED, a byte short",
            Bridge,
            pt::PROVISIONED,
            vec![0; 4],
            E::Length,
        ),
        (
            "PROVISION, version 1",
            Board,
            pt::PROVISION,
            {
                let mut p = ok.clone();
                p[0] = 1;
                p
            },
            E::Version(1),
        ),
        ("PROVISION, empty", Board, pt::PROVISION, vec![], E::Length),
        (
            "PROVISION, cut inside the name",
            Board,
            pt::PROVISION,
            ok[..41].to_vec(),
            E::Length,
        ),
        (
            "PROVISION, missing address count",
            Board,
            pt::PROVISION,
            ok[..44].to_vec(),
            E::Length,
        ),
        (
            "PROVISION, cut inside the last address",
            Board,
            pt::PROVISION,
            short,
            E::Length,
        ),
        (
            "PROVISION, a byte past the last address",
            Board,
            pt::PROVISION,
            long,
            E::Length,
        ),
        (
            "PROVISION, a reserved flag",
            Board,
            pt::PROVISION,
            provision_payload(1, b"rlm", &[a]),
            E::Reserved,
        ),
        (
            "PROVISION, an empty host id",
            Board,
            pt::PROVISION,
            provision_payload(0, b"", &[a]),
            E::Range,
        ),
        (
            "PROVISION, a 33-byte host id",
            Board,
            pt::PROVISION,
            provision_payload(0, &letters(33), &[a]),
            E::Range,
        ),
        (
            "PROVISION, no address",
            Board,
            pt::PROVISION,
            provision_payload(0, b"rlm", &[]),
            E::Range,
        ),
        (
            "PROVISION, five addresses",
            Board,
            pt::PROVISION,
            provision_payload(0, b"rlm", &[a, a, a, a, a]),
            E::Range,
        ),
        (
            "PROVISION, an empty address",
            Board,
            pt::PROVISION,
            provision_payload(0, b"rlm", &[b""]),
            E::Range,
        ),
        (
            "PROVISION, a 64-byte address",
            Board,
            pt::PROVISION,
            provision_payload(0, b"rlm", &[&address(64)]),
            E::Range,
        ),
        (
            "PROVISION, port 0",
            Board,
            pt::PROVISION,
            provision_payload(0, b"rlm", &[b"h:0"]),
            E::Range,
        ),
        (
            "PROVISION, port 65533",
            Board,
            pt::PROVISION,
            provision_payload(0, b"rlm", &[b"h:65533"]),
            E::Range,
        ),
        (
            "PROVISION, no port",
            Board,
            pt::PROVISION,
            provision_payload(0, b"rlm", &[b"192.168.1.20"]),
            E::Range,
        ),
        (
            "PROVISION, a non-UTF-8 host id",
            Board,
            pt::PROVISION,
            provision_payload(0, &[0xFF], &[a]),
            E::Utf8,
        ),
    ];
    let mut cases = cases;
    for (label, name) in invalid_provision_names() {
        let mut p = provision_payload(0, b"h", &[b"h:1"]);
        p.splice(36..42, [name.len() as u8].into_iter().chain(name));
        cases.push((label, Board, pt::PROVISION, p, E::Range));
    }
    cases
        .into_iter()
        .map(|(name, receiver, ty, payload, error)| {
            let f = Frame {
                ty,
                seq: 0,
                payload: &payload,
            };
            assert_eq!(provision::decode(&f, receiver), Err(error), "{name}");
            let mut v = json!({
                "name": name,
                "receiver": receiver_name(receiver),
                "type": ty,
                "payload": hex(&payload),
            });
            v.as_object_mut()
                .expect("object")
                .extend(msg_error_json(error));
            v
        })
        .collect()
}

fn provision_write_rejection_cases() -> Vec<Value> {
    use MsgError as E;
    let id33 = letters(33);
    let a: &[u8] = b"192.168.1.20:7447";
    let over = provision_addresses(253);
    let over_refs: Vec<&[u8]> = over.iter().map(Vec::as_slice).collect();
    let id32 = letters(MAX_ID);
    let cases: Vec<(&str, Prov<'_>, MsgError)> = vec![
        (
            "DEVICE_INFO, an invalid participant id",
            Prov::DeviceInfo(device_info(b"", b"bad/name")),
            E::Range,
        ),
        (
            "DEVICE_INFO, a 33-byte host id",
            Prov::DeviceInfo(device_info(&id33, b"e")),
            E::Range,
        ),
        (
            "DEVICE_INFO, a reserved flag",
            Prov::DeviceInfo(DeviceInfo {
                flags: 2,
                ..device_info(b"", b"e")
            }),
            E::Reserved,
        ),
        (
            "PROVISION, a reserved flag",
            Prov::Provision(Provision {
                flags: 1,
                ..provision_of(b"rlm", &[a])
            }),
            E::Reserved,
        ),
        (
            "PROVISION, no address",
            Prov::Provision(provision_of(b"rlm", &[])),
            E::Range,
        ),
        (
            "PROVISION, port 65533",
            Prov::Provision(provision_of(b"rlm", &[b"h:65533"])),
            E::Range,
        ),
        (
            "PROVISION, an empty host id",
            Prov::Provision(provision_of(b"", &[a])),
            E::Range,
        ),
        (
            "PROVISION, a 253-byte payload",
            Prov::Provision(provision_of(&id32, &over_refs)),
            E::Length,
        ),
    ];
    assert_eq!(
        provision::payload(&cases[7].1, &mut [0; 252]),
        Err(E::Length),
        "the oversized case is over by one"
    );
    let invalid_names = invalid_provision_names();
    let mut cases = cases;
    for (label, name) in &invalid_names {
        cases.push((
            label,
            Prov::Provision(Provision {
                name,
                ..provision_of(b"h", &[b"h:1"])
            }),
            E::Range,
        ));
    }
    cases
        .into_iter()
        .map(|(name, m, error)| {
            let mut wrote = false;
            assert_eq!(
                provision::write(&m, 0, |_| wrote = true),
                Err(error),
                "{name}"
            );
            assert!(!wrote, "{name} writes nothing");
            json!({ "name": name, "msg": prov_json(&m), "error": msg_error_name(error) })
        })
        .collect()
}

#[test]
fn the_file_matches_this_build() {
    let fresh = generate();
    if std::env::var_os(REGENERATE).is_some() {
        let mut text = serde_json::to_string_pretty(&fresh).expect("json");
        text.push('\n');
        std::fs::write(path(), text).expect("write");
    }
    assert_eq!(fresh, load(), "regenerate only when the contract changes");
}

fn cases<'a>(all: &'a Value, section: &str) -> &'a [Value] {
    all[section].as_array().expect("a section")
}

#[test]
fn crc_vectors() {
    for v in cases(&load(), "crc") {
        let data = unhex(&v["data"]);
        assert_eq!(crc::crc16(&data), int::<u16>(&v["crc16"]), "{}", v["name"]);
        assert_eq!(crc::crc32(&data), int::<u32>(&v["crc32"]), "{}", v["name"]);
    }
}

#[test]
fn cobs_vectors() {
    let all = load();
    for v in cases(&all, "cobs_encode") {
        let decoded = unhex(&v["decoded"]);
        let encoded = unhex(&v["encoded"]);
        assert_eq!(encode(&decoded), encoded, "{}", v["name"]);
        let (a, rest) = decoded.split_at(decoded.len() / 3);
        let (b, c) = rest.split_at(rest.len() / 2);
        let mut pieces = Vec::new();
        cobs::encode(&[a, &[], b, c], |x| pieces.push(x));
        assert_eq!(pieces, encoded, "{} in pieces", v["name"]);
        let got = decode_stream(&cat(&[&encoded, &[0]]), 512);
        assert_eq!(got, [Ok(decoded)], "{} decodes back", v["name"]);
    }
    for v in cases(&all, "cobs_decode") {
        let got: Vec<Value> = decode_stream(&unhex(&v["wire"]), int(&v["rx_max"]))
            .iter()
            .map(cobs_result_json)
            .collect();
        assert_eq!(
            &got,
            v["results"].as_array().expect("results"),
            "{}",
            v["name"]
        );
    }
}

#[test]
fn frame_vectors() {
    for v in cases(&load(), "frames") {
        let got: Vec<Value> = decode_stream(&unhex(&v["wire"]), int(&v["rx_max"]))
            .iter()
            .map(frame_result_json)
            .collect();
        assert_eq!(
            &got,
            v["results"].as_array().expect("results"),
            "{}",
            v["name"]
        );
    }
}

#[test]
fn provision_vectors() {
    let all = load();
    for v in cases(&all, "provision") {
        let name = &v["name"];
        let want = unhex(&v["wire"]);
        let seq = int(&v["seq"]);
        with_prov(&v["msg"], |m| {
            let mut out = Vec::new();
            provision::write(&m, seq, |b| out.push(b)).expect("writes");
            assert_eq!(out, want, "{name}");
        });
        assert_eq!(want[0], 0, "{name} starts with a delimiter");
        let bytes = decode_stream(&want, 256).remove(0).expect("decodes");
        let f = Frame::parse(&bytes).expect("frame");
        assert_eq!(f.seq, seq, "{name}");
        let m = provision::decode(&f, receiver_for(f.ty)).expect("valid");
        assert_eq!(prov_json(&m), v["msg"], "{name}");
    }
    for v in cases(&all, "provision_rejections") {
        let payload = unhex(&v["payload"]);
        let f = Frame {
            ty: int(&v["type"]),
            seq: 0,
            payload: &payload,
        };
        let err = provision::decode(&f, receiver_from(&v["receiver"])).expect_err("refused");
        let mut want = msg_error_json(err);
        want.insert("name".into(), v["name"].clone());
        let mut got = v.as_object().expect("object").clone();
        got.retain(|k, _| matches!(k.as_str(), "name" | "error" | "version"));
        assert_eq!(got, want);
    }
    for v in cases(&all, "provision_write_rejections") {
        let mut wrote = false;
        let err = with_prov(&v["msg"], |m| provision::write(&m, 0, |_| wrote = true))
            .expect_err("refused");
        assert!(!wrote, "{}", v["name"]);
        assert_eq!(text(&v["error"]), msg_error_name(err), "{}", v["name"]);
    }
}

#[test]
fn literal_values_not_from_the_crate() {
    assert_eq!(
        crc::crc32(b"The quick brown fox jumps over the lazy dog"),
        0x414F_A339
    );
    assert_eq!(crc::crc16(b"123456789"), 0x29B1);
    assert_eq!(
        encode(&[0x11, 0x22, 0x00, 0x33]),
        [0x03, 0x11, 0x22, 0x02, 0x33]
    );
    let all = load();
    let get_device: &[u8] = &[
        0x00, 0x02, 0x90, 0x08, b'R', b'L', b'M', b'P', 0x02, 0x52, 0x6C, 0x00,
    ];
    assert_eq!(prov_wire(&Prov::GetDevice, 0), get_device);
    let vector = cases(&all, "provision")
        .iter()
        .find(|v| v["name"] == "GET_DEVICE")
        .expect("the GET_DEVICE vector");
    assert_eq!(unhex(&vector["wire"]), get_device);
}
