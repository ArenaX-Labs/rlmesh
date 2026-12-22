use std::time::Duration;

use super::*;

fn inputs(tick_hz: Option<f64>) -> ClockInputs {
    ClockInputs {
        declared_hz: Ok(tick_hz),
        env_chunk: 1,
        model_chunk: Some(16),
        default_replan: 4,
    }
}

#[test]
fn a_stepped_clock_with_no_settings_follows_the_model_cadence_with_no_latency() {
    let summary = Clock::stepped().resolve(&inputs(None)).unwrap().1;
    assert_eq!((summary.replan_every, summary.latency), (4, 0));
    assert_eq!(Clock::default(), Clock::Stepped(Stepped::default()));
}

#[test]
fn ticks_pass_through_and_a_time_resolves_at_the_env_tick_rate() {
    let clock = Clock::stepped()
        .replan_every(Duration::from_millis(160))
        .latency(Duration::from_millis(40));
    let summary = clock.resolve(&inputs(Some(50.0))).unwrap().1;
    assert_eq!((summary.replan_every, summary.latency), (8, 2));
    let ticks = Clock::stepped().replan_every(8).latency(2);
    assert_eq!(ticks.resolve(&inputs(None)).unwrap().0.replan_every(), 8);
}

#[test]
fn a_time_without_a_declared_tick_rate_is_refused_naming_the_setting() {
    let refused = Clock::stepped()
        .replan_every(Duration::from_millis(100))
        .latency(Duration::from_millis(20))
        .resolve(&inputs(None))
        .unwrap_err()
        .to_string();
    assert!(refused.contains(
        "replan_every=100 ms is a time, but the env declares no tick rate to turn it into ticks"
    ));
    assert!(refused.contains("Ticks always work: give replan_every in ticks"));
    assert!(refused.contains("under \"rlmesh.env.v1.tick_hz\""));
    assert!(refused.contains("for this run as the clock's tick_hz"));
    assert!(refused.ends_with("latency=20 ms is a time too; give it in ticks"));
}

#[test]
fn a_fractional_time_is_refused_with_the_two_nearest() {
    let refused = Clock::stepped()
        .replan_every(Duration::from_millis(150))
        .resolve(&inputs(Some(15.0)))
        .unwrap_err()
        .to_string();
    assert!(
        refused.ends_with(
            "replan_every=150 ms is 2.25 ticks at 15 Hz, not a whole number; give \
             replan_every=2 (133.333 ms) or replan_every=3 (200 ms)"
        ),
        "{refused}"
    );
}

#[test]
fn the_schedule_rules_refuse_through_the_clock() {
    let refused = Clock::stepped()
        .replan_every(32)
        .latency(40)
        .resolve(&inputs(None))
        .unwrap_err()
        .to_string();
    assert!(refused.contains("latency=40 ticks exceeds replan_every=32 ticks"));
    assert!(refused.contains(
        "replan_every=32 and latency=40 ticks need 72 actions per predict and the model's chunk \
         is 16"
    ));
}

#[test]
fn the_one_line_text_names_what_the_summary_does_but_the_transport() {
    let chunked = ClockInputs {
        env_chunk: 4,
        ..inputs(Some(50.0))
    };
    let summary = Clock::stepped()
        .replan_every(8)
        .latency(2)
        .resolve(&chunked)
        .unwrap()
        .1;
    let summary = ClockSummary {
        transport: Some(EnvTransport::new(TransportKind::Plays)),
        ..summary
    };
    assert!(summary.to_string().contains("env       plays chunks"));
    assert_eq!(
        summary.one_line(),
        "stepped clock, 50 Hz ticks (env); replan every 8 ticks (160 ms); model chunk 16; env \
         chunk 4; latency 2 ticks simulated (40 ms), elapsed actions dropped; late: never (the \
         world waits)"
    );
    let noted = ClockSummary {
        note: Some("runs followed different clocks".into()),
        ..summary.clone()
    };
    assert_eq!(
        noted.one_line(),
        format!(
            "{}; note: runs followed different clocks",
            summary.one_line()
        )
    );
    let bare = ClockSummary {
        tick_hz: None,
        model_chunk: None,
        env_chunk: 1,
        replan_every: 1,
        latency: 0,
        transport: None,
        ..summary
    };
    assert_eq!(
        bare.one_line(),
        "stepped clock, ticks at no declared rate; replan every 1 tick; model chunk not \
         declared; env chunk 1; latency none (the model is charged no ticks); late: never (the \
         world waits)"
    );
}

#[test]
fn the_summary_names_the_clock_rate_cadence_latency_and_lateness() {
    let summary = Clock::stepped()
        .replan_every(8)
        .latency(2)
        .resolve(&inputs(Some(50.0)))
        .unwrap()
        .1;
    assert_eq!(
        summary.to_string(),
        "clock     stepped, 50 Hz ticks (env)\n\
         replan    every 8 ticks (160 ms); model chunk 16; env chunk 1\n\
         latency   2 ticks simulated (40 ms), elapsed actions dropped\n\
         late      never (the world waits)"
    );
    let bare = ClockSummary {
        tick_hz: None,
        model_chunk: None,
        replan_every: 1,
        latency: 0,
        ..summary
    };
    assert_eq!(
        bare.to_string(),
        "clock     stepped, ticks at no declared rate\n\
         replan    every 1 tick; model chunk not declared; env chunk 1\n\
         latency   none (the model is charged no ticks)\n\
         late      never (the world waits)"
    );
}

#[test]
fn a_clock_prints_as_it_was_built() {
    assert_eq!(Clock::from(Clock::stepped()).to_string(), "Clock.stepped()");
    assert_eq!(
        Clock::from(Clock::stepped().replan_every(8).latency(2)).to_string(),
        "Clock.stepped(replan_every=8, latency=2)"
    );
    assert_eq!(
        Clock::from(Clock::wall().replan_every(Duration::from_millis(100))).to_string(),
        "Clock.wall(replan_every=\"100ms\")"
    );
    assert_eq!(Clock::from(Clock::wall()).name(), "wall");
    assert_eq!(
        Clock::from(
            Clock::stepped()
                .replan_every(Duration::from_millis(100))
                .tick_hz(20.0)
        )
        .to_string(),
        "Clock.stepped(replan_every=\"100ms\", tick_hz=20)"
    );
}

fn contract_with(key: &str, value: rlmesh_spaces::meta::MetaValue) -> rlmesh_spaces::EnvContract {
    rlmesh_spaces::EnvContract {
        metadata: Some([(key.to_string(), value)].into_iter().collect()),
        ..Default::default()
    }
}

#[test]
fn the_tick_rate_is_the_declared_step_rate_and_never_render_fps() {
    use rlmesh_spaces::meta::MetaValue;
    assert_eq!(
        declared_tick_hz(&rlmesh_spaces::EnvContract::default()),
        Ok(None)
    );
    assert_eq!(
        declared_tick_hz(&contract_with("render_fps", MetaValue::Int(30))),
        Ok(None)
    );
    for (value, expected) in [
        (MetaValue::Int(20), Some(20.0)),
        (MetaValue::Float(66.5), Some(66.5)),
    ] {
        let contract = contract_with(crate::ENV_TICK_HZ_KEY, value);
        assert_eq!(declared_tick_hz(&contract), Ok(expected));
    }
    for (bad, shown) in [
        (MetaValue::Int(0), "0"),
        (MetaValue::Float(-5.0), "-5.0"),
        (MetaValue::Float(f64::INFINITY), "inf"),
        (MetaValue::Float(f64::NAN), "NaN"),
        (MetaValue::String("20".into()), "\"20\""),
    ] {
        assert_eq!(
            declared_tick_hz(&contract_with(crate::ENV_TICK_HZ_KEY, bad)).unwrap_err(),
            format!(
                "the env declares metadata[\"rlmesh.env.v1.tick_hz\"]={shown}, which is not a \
                 positive number of steps per second"
            )
        );
    }
}

fn plan(stepped: Stepped, has_chunk: Option<bool>) -> ClockPlan {
    ClockPlan {
        stepped,
        default_replan: Some(1),
        model_chunk: None,
        has_chunk,
    }
}

#[test]
fn a_render_fps_env_refuses_a_time_and_a_declared_one_resolves_it_at_its_step_rate() {
    use rlmesh_spaces::meta::MetaValue;
    let clock = plan(
        Clock::stepped().replan_every(Duration::from_millis(100)),
        None,
    );
    let pendulum = contract_with("render_fps", MetaValue::Int(30));
    let refused = clock.resolve(&pendulum).unwrap_err().to_string();
    assert!(
        refused.contains("the env declares no tick rate"),
        "{refused}"
    );
    let declared = contract_with(crate::ENV_TICK_HZ_KEY, MetaValue::Int(20));
    let summary = clock.resolve(&declared).unwrap().1;
    assert_eq!((summary.replan_every, summary.tick_hz), (2, Some(20.0)));
    assert!(
        summary
            .to_string()
            .starts_with("clock     stepped, 20 Hz ticks (env)\n")
    );
}

#[test]
fn a_given_tick_rate_stands_in_for_an_env_that_declares_none_and_never_contradicts_one() {
    use rlmesh_spaces::meta::MetaValue;
    let given = Clock::stepped()
        .replan_every(Duration::from_millis(100))
        .tick_hz(20.0);
    let summary = plan(given, None)
        .resolve(&rlmesh_spaces::EnvContract::default())
        .unwrap()
        .1;
    assert_eq!((summary.replan_every, summary.tick_hz_given), (2, true));
    assert!(
        summary
            .to_string()
            .starts_with("clock     stepped, 20 Hz ticks (given)\n")
    );
    let agrees = contract_with(crate::ENV_TICK_HZ_KEY, MetaValue::Float(20.0));
    let summary = plan(given, None).resolve(&agrees).unwrap().1;
    assert!(!summary.tick_hz_given);
    let contradicts = contract_with(crate::ENV_TICK_HZ_KEY, MetaValue::Int(30));
    let refused = plan(given, None)
        .resolve(&contradicts)
        .unwrap_err()
        .to_string();
    assert_eq!(
        refused,
        "tick_hz=20 contradicts the env's declared step rate of 30 Hz \
         (under \"rlmesh.env.v1.tick_hz\"); drop tick_hz, which only stands in for an env \
         that declares none"
    );
    let ticks_only = plan(Clock::stepped().replan_every(3).tick_hz(20.0), None);
    assert!(
        ticks_only
            .resolve(&contradicts)
            .unwrap_err()
            .to_string()
            .contains("contradicts")
    );
    for bad in [0.0, -1.0, f64::NAN] {
        let refused = plan(Clock::stepped().tick_hz(bad), None)
            .resolve(&rlmesh_spaces::EnvContract::default())
            .unwrap_err()
            .to_string();
        assert!(
            refused.contains("is not a positive number of steps per second"),
            "{refused}"
        );
    }
}

#[test]
fn a_malformed_declaration_refuses_only_a_run_that_needs_the_rate() {
    use rlmesh_spaces::meta::MetaValue;
    let bad = contract_with(crate::ENV_TICK_HZ_KEY, MetaValue::String("fast".into()));
    let ticks = plan(Clock::stepped().replan_every(1), None).resolve(&bad);
    assert_eq!(ticks.unwrap().1.tick_hz, None);
    let refused = plan(Clock::stepped().latency(Duration::from_millis(10)), None)
        .resolve(&bad)
        .unwrap_err()
        .to_string();
    assert!(
        refused.starts_with("the env declares metadata"),
        "{refused}"
    );
    assert!(!refused.contains("declares no tick rate"), "{refused}");
}

#[test]
fn a_time_within_half_a_microsecond_of_a_tick_count_is_that_count() {
    let resolve = |time: Duration, hz: f64| {
        Clock::stepped()
            .replan_every(time)
            .resolve(&inputs(Some(hz)))
            .map(|(schedule, _)| schedule.replan_every())
    };
    assert_eq!(resolve(Duration::from_micros(33_333), 30.0).unwrap(), 1);
    assert_eq!(resolve(Duration::from_micros(333_333), 30.0).unwrap(), 10);
    assert_eq!(resolve(Duration::from_millis(15), 1.0 / 0.015).unwrap(), 1);
    assert_eq!(
        resolve(Duration::from_millis(150), 1.0 / 0.015).unwrap(),
        10
    );
    assert!(resolve(Duration::from_micros(33_330), 30.0).is_err());
}

#[test]
fn a_refused_time_suggests_tick_counts_that_are_themselves_accepted() {
    let refused = |name: &str, time: Duration, hz: f64| {
        let clock = match name {
            "replan_every" => Clock::stepped().replan_every(time),
            _ => Clock::stepped().replan_every(4).latency(time),
        };
        clock.resolve(&inputs(Some(hz))).unwrap_err().to_string()
    };
    assert_eq!(
        refused("replan_every", Duration::from_millis(20), 30.0),
        "replan_every=20 ms is shorter than one tick at 30 Hz; give replan_every=1 (33.333 ms)"
    );
    assert_eq!(
        refused("latency", Duration::from_micros(1), 50.0),
        "latency=0.001 ms is shorter than one tick at 50 Hz; give latency=0 (0 ms) or \
         latency=1 (20 ms)"
    );
    assert_eq!(
        refused("replan_every", Duration::from_secs(100_000_000), 50.0),
        "replan_every=100000000000 ms is 5000000000 ticks at 50 Hz, more than the 4294967295 \
         ticks a setting holds"
    );
    let message = refused("replan_every", Duration::from_millis(150), 15.0);
    for suggestion in ["replan_every=2", "replan_every=3"] {
        assert!(message.contains(suggestion), "{message}");
        let ticks: u32 = suggestion["replan_every=".len()..].parse().unwrap();
        assert!(
            Clock::stepped()
                .replan_every(ticks)
                .resolve(&inputs(Some(15.0)))
                .is_ok()
        );
    }
}

#[test]
fn a_model_with_no_chunked_predict_reports_the_cadence_it_ran_and_why() {
    let summary = plan(Clock::stepped().replan_every(8).latency(2), Some(false))
        .resolve(&contract_with(
            crate::ENV_TICK_HZ_KEY,
            rlmesh_spaces::meta::MetaValue::Int(50),
        ))
        .unwrap()
        .1;
    assert_eq!((summary.replan_every, summary.latency), (1, 1));
    assert_eq!(
        summary.to_string(),
        "clock     stepped, 50 Hz ticks (env)\n\
         replan    every 1 tick (20 ms); model chunk not declared; env chunk 1\n\
         latency   1 tick simulated (20 ms), elapsed actions dropped (a lone action plays late)\n\
         late      never (the world waits)\n\
         note      the model defines no predict_chunk(), so it replanned every tick: \
         replan_every=8 ran as 1 and latency=2 as 1"
    );
    let chunked = plan(Clock::stepped().replan_every(8).latency(2), Some(true))
        .resolve(&rlmesh_spaces::EnvContract::default())
        .unwrap()
        .1;
    assert_eq!(
        (chunked.replan_every, chunked.latency, chunked.note),
        (8, 2, None)
    );
}

#[test]
fn a_time_with_a_given_rate_is_checked_before_the_run_connects() {
    let clock = Clock::stepped()
        .replan_every(Duration::from_millis(200))
        .latency(Duration::from_millis(300))
        .tick_hz(20.0);
    let early = ClockPlan {
        model_chunk: Some(16),
        ..plan(clock, Some(true))
    };
    assert_eq!(early.known_replan(), Some(4));
    let refused = early.check_known().unwrap_err().to_string();
    assert!(
        refused.starts_with("latency=6 ticks exceeds replan_every=4 ticks"),
        "{refused}"
    );
    let declared = plan(
        Clock::stepped().replan_every(Duration::from_millis(200)),
        None,
    );
    assert_eq!(declared.known_replan(), None);
    assert!(declared.check_known().is_ok());
}

#[test]
fn a_refusal_names_what_the_caller_wrote() {
    let refused = Clock::stepped()
        .replan_every(Duration::from_millis(100))
        .latency(Duration::from_millis(150))
        .resolve(&inputs(Some(20.0)))
        .unwrap_err()
        .to_string();
    assert!(
        refused.ends_with(
            "(replan_every=\"100ms\" is 2 ticks at 20 Hz; latency=\"150ms\" is 3 ticks at 20 Hz)"
        ),
        "{refused}"
    );
    let unset = Clock::stepped()
        .latency(5)
        .resolve(&inputs(None))
        .unwrap_err()
        .to_string();
    assert!(
        unset
            .ends_with("(replan_every was not given, so it is the model's own cadence of 4 ticks)"),
        "{unset}"
    );
    let written = Clock::stepped()
        .replan_every(2)
        .latency(3)
        .resolve(&inputs(None))
        .unwrap_err()
        .to_string();
    assert!(!written.contains('('), "{written}");
}

#[test]
fn merged_clocks_keep_a_shared_clock_and_name_each_one_that_differs() {
    let at = |replan_every: u32, hz: f64| {
        Clock::stepped()
            .replan_every(replan_every)
            .resolve(&inputs(Some(hz)))
            .unwrap()
            .1
    };
    let (a, b) = (at(2, 20.0), at(3, 30.0));
    assert_eq!(merge_clocks([Some(&a), Some(&a)]), Some(a.clone()));
    assert_eq!(merge_clocks([None, None]), None);
    let merged = merge_clocks([Some(&a), Some(&b), None]).unwrap();
    assert_eq!(merged.replan_every, 2);
    assert_eq!(
        merged.note.as_deref(),
        Some(
            "the routes followed different clocks, so this is the first one's: route 0: \
             replan every 2 ticks, latency 0 ticks at 20 Hz; route 1: replan every 3 ticks, \
             latency 0 ticks at 30 Hz; route 2: no clock"
        )
    );
    let reversed = merge_clocks([None, Some(&b), Some(&a)]).unwrap();
    assert_eq!(reversed.replan_every, 3);
    assert_eq!(
        reversed.note.as_deref(),
        Some(
            "the routes followed different clocks, so this is the first one's: route 0: no \
             clock; route 1: replan every 3 ticks, latency 0 ticks at 30 Hz; route 2: replan \
             every 2 ticks, latency 0 ticks at 20 Hz"
        )
    );
}

#[test]
fn a_span_parses_ticks_or_a_time_with_its_unit() {
    let parse = |text: &str| text.parse::<Span>();
    assert_eq!(parse("8").unwrap(), Span::Ticks(8));
    assert_eq!(
        parse("100ms").unwrap(),
        Span::Time(Duration::from_millis(100))
    );
    assert_eq!(
        parse(" 0.1 s").unwrap(),
        Span::Time(Duration::from_millis(100))
    );
    assert_eq!(
        parse("500us").unwrap(),
        Span::Time(Duration::from_micros(500))
    );
    for bad in ["", "ms", "-1ms", "8 ticks", "1.5", "nanms"] {
        let refused = parse(bad).unwrap_err().to_string();
        assert!(
            refused.contains("is neither ticks nor a time"),
            "{bad}: {refused}"
        );
    }
}

#[test]
fn a_described_rate_fills_a_contract_that_declares_none_and_never_overrides_one() {
    use rlmesh_spaces::meta::MetaValue;
    let mut bare = rlmesh_spaces::EnvContract::default();
    adopt_tick_hz(&mut bare, 0.0);
    assert_eq!(declared_tick_hz(&bare), Ok(None));
    adopt_tick_hz(&mut bare, 20.0);
    assert_eq!(declared_tick_hz(&bare), Ok(Some(20.0)));
    let mut own = contract_with(crate::ENV_TICK_HZ_KEY, MetaValue::Int(30));
    adopt_tick_hz(&mut own, 20.0);
    assert_eq!(declared_tick_hz(&own), Ok(Some(30.0)));
}

#[test]
fn a_positive_time_never_resolves_to_zero_ticks() {
    let latency = |time: Duration| {
        Clock::stepped()
            .replan_every(4)
            .latency(time)
            .resolve(&inputs(Some(50.0)))
            .map(|(schedule, _)| schedule.latency())
    };
    assert_eq!(latency(Duration::ZERO).unwrap(), 0);
    assert_eq!(
        latency(Duration::from_nanos(10)).unwrap_err().to_string(),
        "latency=0.01 us is shorter than one tick at 50 Hz; give latency=0 (0 ms) or latency=1 \
         (20 ms)"
    );
    let refused = Clock::stepped()
        .replan_every(Duration::from_nanos(400))
        .resolve(&inputs(Some(50.0)))
        .unwrap_err()
        .to_string();
    assert_eq!(
        refused,
        "replan_every=0.4 us is shorter than one tick at 50 Hz; give replan_every=1 (20 ms)"
    );
    let refused = "0.0001us".parse::<Span>().unwrap_err().to_string();
    assert!(refused.contains("finer than a nanosecond"), "{refused}");
}

#[test]
fn a_time_within_half_a_microsecond_of_a_tick_count_is_accepted_however_it_was_written() {
    let replan = |text: &str| {
        Clock::stepped()
            .replan_every(text.parse::<Span>().unwrap())
            .resolve(&inputs(Some(50.0)))
            .map(|(schedule, _)| schedule.replan_every())
    };
    assert_eq!(replan("160.0001ms").unwrap(), 8);
    assert_eq!(replan("159.9996ms").unwrap(), 8);
    assert!(replan("160.0006ms").is_err());
}

#[test]
fn a_whole_tick_count_too_large_for_a_setting_is_refused_as_too_large() {
    let refused = Clock::stepped()
        .replan_every(Duration::from_secs(1 << 32))
        .resolve(&inputs(Some(1.0)))
        .unwrap_err()
        .to_string();
    assert_eq!(
        refused,
        "replan_every=4294967296000 ms is 4294967296 ticks at 1 Hz, more than the 4294967295 \
         ticks a setting holds"
    );
    let refused = Clock::stepped()
        .replan_every(Duration::from_millis(10))
        .resolve(&inputs(Some(50.0)))
        .unwrap_err()
        .to_string();
    assert!(!refused.contains("replan_every=0"), "{refused}");
}

#[test]
fn an_envs_chunk_sets_the_cadence_a_model_leaves_open_and_must_divide_one_it_declares() {
    use rlmesh_spaces::meta::MetaValue;
    let chunked = contract_with(crate::ENV_CHUNK_KEY, MetaValue::Int(16));
    let open = ClockPlan {
        stepped: Clock::stepped(),
        default_replan: None,
        model_chunk: Some(32),
        has_chunk: Some(true),
    };
    let (schedule, summary) = open.resolve(&chunked).unwrap();
    assert_eq!((schedule.replan_every(), summary.env_chunk), (16, 16));
    let plain = contract_with("render_fps", MetaValue::Int(30));
    assert_eq!(open.resolve(&plain).unwrap().0.replan_every(), 1);
    let declared = ClockPlan {
        default_replan: Some(32),
        ..open
    };
    assert_eq!(declared.resolve(&chunked).unwrap().0.replan_every(), 32);
    let uneven = ClockPlan {
        default_replan: Some(8),
        ..open
    };
    let refused = uneven.resolve(&chunked).unwrap_err().to_string();
    assert!(refused.contains("16"), "{refused}");
    let unchunked = ClockPlan {
        has_chunk: Some(false),
        ..open
    };
    let refused = unchunked.resolve(&chunked).unwrap_err().to_string();
    assert!(
        refused.contains("predict_chunk()") && refused.contains("16 ticks"),
        "{refused}"
    );
    for bad in [
        MetaValue::Int(0),
        MetaValue::Float(16.0),
        MetaValue::Int(2048),
    ] {
        let why = declared_env_chunk(&contract_with(crate::ENV_CHUNK_KEY, bad)).unwrap_err();
        assert!(why.contains("whole number of actions"), "{why}");
    }
}
