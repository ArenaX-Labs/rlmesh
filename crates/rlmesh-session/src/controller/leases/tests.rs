use super::*;
use crate::wire::{
    ClockMapping, CtlError, CtlStatus, Epoch, Fingerprint, LastStop, LeaseEnd, LeaseToken,
    PartSpec, ParticipantInfo, PriorityClass, Reason, ReasonCode, Role, SessionId,
};

const MS: i64 = 1_000_000;
const PART: ChannelId = ChannelId(3);

fn id(name: &str) -> ParticipantId {
    ParticipantId::new(name).expect("id")
}

fn lease(holder: &str, priority: PriorityClass, token: u64) -> Lease {
    Lease {
        channel: PART,
        holder: id(holder),
        priority,
        token: LeaseToken(token),
        ttl_ns: 300 * MS as u64,
        granted_ns: 0,
        expires_ns: 10_000 * MS,
        binding: Fingerprint::from(7),
        key_id: 0,
    }
}

fn end(lease: Lease, code: ReasonCode, revision: u64) -> LeaseEnd {
    LeaseEnd {
        lease,
        reason: Reason {
            revision,
            ..Reason::new(code)
        },
        by: None,
        to: None,
    }
}

fn snapshot(revision: u64, leases: Vec<Lease>, ended: Vec<LeaseEnd>) -> AuthoritySnapshot {
    AuthoritySnapshot {
        session: SessionId::new(),
        epoch: Epoch(1),
        revision,
        mode: Mode::Active,
        estop_latched: false,
        roster: Vec::new(),
        leases,
        clocks: Vec::new(),
        host_ns: revision.cast_signed() * MS,
        parts: Vec::new(),
        protocol_minor: 0,
        supports: Vec::new(),
        clock_mode: ClockMode::Wall,
        tick_ns: 0,
        bindings: Vec::new(),
        contract: BTreeMap::new(),
        demands: Vec::new(),
        mode_reason: Reason::default(),
        ended,
        last_stop: LastStop::default(),
        held: Vec::new(),
    }
}

fn reply(result: Result<(), CtlError>, state: AuthoritySnapshot) -> CtlReply {
    CtlReply {
        request_id: 0,
        leases: state.leases.clone(),
        result,
        state,
        keys: Vec::new(),
    }
}

struct Race {
    model: ParticipantId,
    leases: Leases,
    taken: AuthoritySnapshot,
    handed_back: AuthoritySnapshot,
}

fn race() -> Race {
    let model = id("model");
    let leases = Leases::new(&model, &[PART], None, Arc::default());
    let held = lease("model", PriorityClass::Model, 1);
    let operator = lease("operator", PriorityClass::Operator, 2);
    let granted = reply(Ok(()), snapshot(1, vec![held.clone()], Vec::new()));
    let _ = leases.group().request_some(&[PART], held.binding, None, 0);
    leases.on_grant_reply(&model, &[PART], &granted, None, MS);
    let _ = leases
        .group()
        .request_some(&[PART], held.binding, None, 400 * MS);
    let preempted = LeaseEnd {
        by: Some(operator.clone()),
        ..end(held, ReasonCode::Preempted, 2)
    };
    let returned = LeaseEnd {
        to: Some(model.clone()),
        ..end(operator.clone(), ReasonCode::Released, 3)
    };
    Race {
        model,
        leases,
        taken: snapshot(2, vec![operator], vec![preempted.clone()]),
        handed_back: snapshot(3, Vec::new(), vec![preempted, returned]),
    }
}

fn busy() -> CtlError {
    CtlError::new(CtlStatus::LeaseBusy, "held by operator at Operator")
}

fn handed_back(leases: &Leases) -> usize {
    leases
        .events
        .lock()
        .expect("events")
        .iter()
        .filter(|e| matches!(e, RunEvent::HandedBack { .. }))
        .count()
}

#[test]
fn a_refusal_taken_in_after_the_hand_back_leaves_the_part_resumed() {
    let Race {
        model,
        leases,
        taken,
        handed_back: back,
    } = race();
    leases.apply(&model, &back, None, 410 * MS);
    assert!(leases.parked().is_empty(), "handed back");
    assert_eq!(handed_back(&leases), 1);
    let refused = reply(Err(busy()), taken);
    leases.on_grant_reply(&model, &[PART], &refused, None, 420 * MS);
    assert!(leases.parked().is_empty(), "{:?}", leases.parked());
    assert_eq!(handed_back(&leases), 1);
}

#[test]
fn a_refusal_taken_in_before_the_hand_back_parks_until_it() {
    let Race {
        model,
        leases,
        taken,
        handed_back: back,
    } = race();
    let refused = reply(Err(busy()), taken);
    leases.on_grant_reply(&model, &[PART], &refused, None, 410 * MS);
    let parked: Vec<String> = leases.parked().iter().map(|p| p.by.to_string()).collect();
    assert_eq!(parked, ["operator"]);
    leases.apply(&model, &back, None, 420 * MS);
    assert!(leases.parked().is_empty(), "{:?}", leases.parked());
    assert_eq!(handed_back(&leases), 1);
}

fn info(name: &str, present: bool) -> ParticipantInfo {
    ParticipantInfo {
        id: id(name),
        name: name.into(),
        roles: vec![Role::Embodiment],
        priority: PriorityClass::Operator,
        attached_ns: 0,
        protocol_minor: 0,
        supports: Vec::new(),
        requires: Vec::new(),
        workflow_edition: String::new(),
        present,
        left: None,
        device: "local".into(),
        generation: 1,
    }
}

fn mapped(name: &str) -> ClockMapping {
    ClockMapping {
        participant: id(name),
        offset_ns: 0,
        error_ns: 0,
        rtt_ns: 0,
        sample_ns: 0,
        drift_bound_ppm: 0.0,
    }
}

fn arm(robot: &str, channel: u32) -> PartSpec {
    let mut part = crate::spec::normalise(
        &id(robot),
        crate::wire::version::SPEC_VERSION,
        r#"{"arm": {"kind": "joints", "count": 2, "hz": 100, "command": "position", "safe": "stop"}}"#,
    )
    .expect("part")
    .remove(0);
    part.channel = ChannelId(channel);
    part
}

#[test]
fn the_clocks_to_wait_for_are_this_controllers_and_each_present_robots_once() {
    let me = id("model");
    let channels = [ChannelId(1), ChannelId(2), ChannelId(3), ChannelId(4)];
    let roster = vec![
        info("a", true),
        info("b", true),
        info("gone", false),
        info("model", true),
    ];
    let mut view = snapshot(1, Vec::new(), Vec::new());
    view.roster = roster;
    view.parts = vec![arm("a", 1), arm("a", 2), arm("b", 3), arm("gone", 4)];
    let cases: [(&str, ClockMode, Vec<&str>, Vec<&str>); 4] = [
        (
            "all mapped",
            ClockMode::Wall,
            vec!["a", "b", "model"],
            vec![],
        ),
        ("one robot", ClockMode::Wall, vec!["b", "model"], vec!["a"]),
        (
            "the controller",
            ClockMode::Wall,
            vec!["a"],
            vec!["model", "b"],
        ),
        ("not wall", ClockMode::Virtual, vec![], vec![]),
    ];
    for (case, mode, clocks, unmapped) in cases {
        view.clock_mode = mode;
        view.clocks = clocks.into_iter().map(mapped).collect();
        let got: Vec<&str> = unmapped_clocks(&view, &me, &channels)
            .into_iter()
            .map(ParticipantId::as_str)
            .collect();
        assert_eq!(got, unmapped, "{case}");
    }
}

#[test]
fn a_hand_back_resumes_only_the_parts_its_giver_took() {
    let model = id("model");
    let (a, b) = (ChannelId(3), ChannelId(4));
    let operator = lease("operator", PriorityClass::Operator, 2);
    let parked = |part: ChannelId, by: &str| Parked {
        part: part.to_string(),
        by: id(by),
        priority: PriorityClass::Operator,
    };
    let cases = [
        (
            vec![parked(a, "operator"), parked(b, "operator")],
            vec![parked(b, "operator")],
        ),
        (vec![parked(a, "safety")], vec![parked(a, "safety")]),
    ];
    for (before, after) in cases {
        let leases = Leases::new(&model, &[a, b], None, Arc::default());
        leases.parked().extend(before);
        let returned = LeaseEnd {
            to: Some(model.clone()),
            ..end(operator.clone(), ReasonCode::Released, 3)
        };
        leases.apply(&model, &snapshot(3, Vec::new(), vec![returned]), None, MS);
        assert_eq!(*leases.parked(), after);
    }
}
