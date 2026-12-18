use std::time::Duration;

use super::*;

fn inputs(tick_hz: Option<f64>) -> ClockInputs {
    ClockInputs {
        tick_hz,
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
    assert!(refused.contains("latency=20 ms is a time"));
    assert!(refused.contains("metadata[\"render_fps\"]"));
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
    assert!(refused.contains("replan_every=32 ticks exceeds the model's chunk of 16 actions"));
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
         latency   2 ticks simulated (40 ms)\n\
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
}

#[test]
fn the_tick_rate_is_a_positive_render_fps() {
    use rlmesh_spaces::meta::MetaValue;
    let mut contract = rlmesh_spaces::EnvContract::default();
    assert_eq!(tick_rate(&contract), None);
    for (value, expected) in [
        (MetaValue::Int(50), Some(50.0)),
        (MetaValue::Float(12.5), Some(12.5)),
        (MetaValue::Int(0), None),
        (MetaValue::String("50".into()), None),
    ] {
        contract.metadata = Some([(TICK_RATE_KEY.to_string(), value)].into_iter().collect());
        assert_eq!(tick_rate(&contract), expected);
    }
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
