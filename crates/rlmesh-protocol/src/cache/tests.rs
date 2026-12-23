use super::*;
use crate::spec::{ControllerSpec, RunOptions, bind, normalise};
use crate::wire::version::SPEC_VERSION;
use crate::wire::{EdgeMode, LeaseToken, ParticipantId, ReasonCode};

const MS: i64 = 1_000_000;

fn cache(allow_hold: bool) -> (InputCache, ChannelId, ChannelId, ChannelId) {
    let mut parts = normalise(
        &ParticipantId::new("robot").expect("id"),
        SPEC_VERSION,
        r#"{"ft": {"kind": "wrench", "frame": "tool0", "hz": 1000},
            "arm": {"kind": "joints", "count": 2, "hz": 1000, "command": "position", "safe": "stop"},
            "cam": {"kind": "camera", "width": 4, "height": 4, "hz": 30},
            "task": {"kind": "text"}}"#,
    )
    .expect("robot");
    for (i, p) in parts.iter_mut().enumerate() {
        p.channel = ChannelId(10 * (i as u32 + 1));
        p.applied_channel = p
            .command
            .as_ref()
            .map(|_| ChannelId(10 * (i as u32 + 1) + 1));
    }
    let hold = if allow_hold {
        r#", "allow": ["hold"]"#
    } else {
        ""
    };
    let spec = ControllerSpec::parse(&format!(
        r#"{{"hz": 200,
            "inputs": {{"ft": {{"kind": "wrench", "at": "ft", "history": 4, "allow": ["warmup"]}},
                       "q": {{"kind": "joints", "at": "arm", "fields": ["pos"], "max_age_ms": 10{hold}}},
                       "last": {{"kind": "joints", "at": "arm", "source": "applied"}},
                       "prompt": {{"kind": "text", "at": "task"}},
                       "low": {{"kind": "camera", "at": "low", "optional": true, "size": [4, 4],
                                "allow": ["blank"]}}}}}}"#
    ))
    .expect("controller");
    let binding = bind(&spec, &parts, &RunOptions::named("p")).expect("bound");
    let mut cache = InputCache::new(&binding);
    cache.push(ChannelId(40), Epoch(1), sample(1, 0, b'a'));
    (cache, ChannelId(10), ChannelId(20), ChannelId(21))
}

fn sample(seq: u64, capture_ms: i64, value: u8) -> Cached {
    Cached {
        seq,
        capture_ns: Some(capture_ms * MS),
        error_ns: 0,
        payload: Bytes::from(vec![value; 8]),
        applied: None,
    }
}

fn applied(seq: u64, capture_ms: i64, value: Option<u8>) -> Cached {
    Cached {
        payload: value.map_or_else(Bytes::new, |v| Bytes::from(vec![v; 8])),
        applied: Some(Applied {
            made_safe: None,
            mode: if value.is_some() {
                EdgeMode::Driving
            } else {
                EdgeMode::Idle
            },
            present: value.is_some(),
            lease_token: LeaseToken(1),
            chunk_seq: 1,
            action_index: 0,
            reason: ReasonCode::Unspecified,
        }),
        ..sample(seq, capture_ms, 0)
    }
}

#[test]
fn the_first_start_waits_for_every_input_and_blanks_never_wait() {
    let (mut cache, ft, q, last) = cache(false);
    let skip = cache.snapshot(10 * MS, 0).expect_err("nothing yet");
    assert_eq!(skip.waiting, ["ft", "q", "last"]);
    cache.push(ft, Epoch(1), sample(1, 9, 1));
    cache.push(q, Epoch(1), sample(1, 9, 2));
    cache.push(last, Epoch(1), applied(1, 9, Some(3)));
    let snap = cache.snapshot(10 * MS, 0).expect("warmup pads ft");
    let ft_input = snap.input("ft").expect("ft");
    assert_eq!((ft_input.samples.len(), ft_input.padded), (4, 3));
    assert!(snap.input("low").expect("low").blank);
    assert_eq!(
        snap.based_on,
        [
            InputRange::one(ft, 1),
            InputRange::one(q, 1),
            InputRange::one(last, 1),
            InputRange::one(ChannelId(40), 1)
        ]
    );
}

#[test]
fn a_stale_required_input_skips_the_start_unless_held() {
    let (mut cache, ft, q, last) = cache(false);
    cache.push(ft, Epoch(1), sample(1, 0, 1));
    cache.push(q, Epoch(1), sample(1, 0, 2));
    cache.push(last, Epoch(1), applied(1, 0, Some(3)));
    assert!(cache.snapshot(9 * MS, 0).is_ok());
    let mut late = sample(2, 0, 2);
    late.error_ns = 500_000;
    cache.push(q, Epoch(1), late);
    assert_eq!(
        cache
            .snapshot(9 * MS + 600_000, 500_000)
            .expect_err("stale")
            .stale,
        ["q"]
    );
    let (mut held, ft, q, last) = self::cache(true);
    held.push(ft, Epoch(1), sample(1, 0, 1));
    held.push(q, Epoch(1), sample(1, 0, 2));
    held.push(last, Epoch(1), applied(1, 0, Some(3)));
    let snap = held.snapshot(12 * MS, 0).expect("held");
    assert!(snap.input("q").expect("q").stale, "delivered, flagged");
    let mut unmapped = sample(2, 0, 2);
    unmapped.capture_ns = None;
    held.push(q, Epoch(1), unmapped);
    assert!(
        held.snapshot(MS, 0)
            .expect("held")
            .input("q")
            .expect("q")
            .stale
    );
    held.push(q, Epoch(1), sample(3, 100, 2));
    let q_input = held
        .snapshot(MS, 0)
        .expect("held")
        .input("q")
        .cloned()
        .expect("q");
    assert!(q_input.future && q_input.stale);
}

#[test]
fn a_gap_inside_a_window_skips_until_it_is_filled_or_a_new_window_exists() {
    let (mut cache, ft, q, last) = cache(false);
    cache.push(q, Epoch(1), sample(1, 9, 2));
    cache.push(last, Epoch(1), applied(1, 9, Some(3)));
    for seq in [1, 2, 4, 5] {
        cache.push(ft, Epoch(1), sample(seq, 9, seq as u8));
    }
    assert_eq!(cache.snapshot(10 * MS, 0).expect_err("gap").gaps, ["ft"]);
    assert_eq!(cache.gap(ft), Some((Epoch(1), 2, 3)));
    cache.push(ft, Epoch(1), sample(3, 9, 3));
    let window: Vec<u64> = cache
        .snapshot(10 * MS, 0)
        .expect("filled")
        .input("ft")
        .expect("ft")
        .samples
        .iter()
        .map(|s| s.seq)
        .collect();
    assert_eq!(window, [2, 3, 4, 5]);
    for seq in 7..=10 {
        cache.push(ft, Epoch(1), sample(seq, 9, 0));
    }
    assert!(cache.snapshot(10 * MS, 0).is_ok());
    assert_eq!(cache.gap(ft), None);
}

#[test]
fn epochs_never_seed_each_other_and_applied_gaps_carry_the_value() {
    let (mut cache, ft, q, last) = cache(false);
    for seq in 1..=4 {
        cache.push(ft, Epoch(1), sample(seq, 9, 0));
    }
    cache.push(q, Epoch(1), sample(1, 9, 2));
    cache.push(last, Epoch(1), applied(1, 9, Some(7)));
    cache.push(last, Epoch(1), applied(2, 9, None));
    let snap = cache.snapshot(10 * MS, 0).expect("ok");
    assert_eq!(
        snap.input("last").expect("last").samples[0].payload,
        Bytes::from(vec![7_u8; 8]),
        "a tick that dispatched nothing keeps the previous value"
    );
    cache.advance(Epoch(2));
    assert_eq!(
        cache.snapshot(10 * MS, 0).expect_err("cleared").waiting,
        ["ft", "q", "last"]
    );
    cache.push(ft, Epoch(1), sample(5, 9, 0));
    cache.push(ft, Epoch(2), sample(6, 9, 9));
    cache.push(q, Epoch(2), sample(2, 9, 2));
    cache.push(last, Epoch(2), applied(3, 9, Some(1)));
    let snap = cache.snapshot(10 * MS, 0).expect("warmup");
    let ft_input = snap.input("ft").cloned().expect("ft");
    assert_eq!((ft_input.padded, ft_input.samples[3].seq), (3, 6));
    assert_eq!(snap.input("prompt").expect("prompt").samples[0].seq, 1);
    cache.push(ft, Epoch(3), sample(7, 9, 9));
    let snap = cache.snapshot(10 * MS, 0).expect("warmup");
    let ft_input = snap.input("ft").cloned().expect("ft");
    assert_eq!(
        (ft_input.padded, ft_input.samples[3].seq),
        (3, 7),
        "a newer epoch's first sample starts the window over"
    );
}
