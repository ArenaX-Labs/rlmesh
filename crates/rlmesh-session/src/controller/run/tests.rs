use std::cell::{Cell, RefCell};
use std::fmt::Debug;

use crate::cache::Snapshot;
use crate::error::SessionError;
use crate::wire::ReasonCode;

use super::*;

const MS: i64 = 1_000_000;
const T0: i64 = 1_000 * MS;

struct World {
    now: Cell<i64>,
    schedule: Mutex<StartSchedule>,
    halt: RefCell<Option<Halt>>,
    offset: Cell<i64>,
    /// The lease token it holds every part under.
    holds: Cell<Option<u64>>,
    held_by: Cell<Option<bool>>,
    yielded: Cell<u32>,
    not_finite: Cell<bool>,
    taken_over: Cell<bool>,
    asked_why: Cell<u32>,
    gone: RefCell<Vec<String>>,
    skip: RefCell<Option<Skip>>,
    undecodable: Cell<bool>,
    unpackable: Cell<bool>,
    recovered: RefCell<Vec<i64>>,
    wanted: Cell<u32>,
    published: Cell<u64>,
}

impl World {
    fn new(replan_hz: f64) -> Self {
        Self {
            now: Cell::new(T0),
            schedule: Mutex::new(StartSchedule::new(replan_hz)),
            halt: RefCell::new(None),
            offset: Cell::new(0),
            holds: Cell::new(Some(1)),
            held_by: Cell::new(None),
            yielded: Cell::new(0),
            not_finite: Cell::new(false),
            taken_over: Cell::new(false),
            asked_why: Cell::new(0),
            gone: RefCell::new(Vec::new()),
            skip: RefCell::new(None),
            undecodable: Cell::new(false),
            unpackable: Cell::new(false),
            recovered: RefCell::new(Vec::new()),
            wanted: Cell::new(0),
            published: Cell::new(0),
        }
    }

    fn stats(&self) -> RunStats {
        self.schedule.lock().expect("schedule").stats()
    }

    fn skipped(&self, reason: SkipReason) -> u64 {
        self.stats().skipped(reason)
    }
}

impl RunIo for World {
    fn halted(&self, _run: u64) -> Option<Halt> {
        self.halt.borrow_mut().take()
    }

    fn report_waiting(&self, _reported: &mut Option<String>) {}

    fn set_phase_offset(&self, offset_ns: i64) {
        self.offset.set(offset_ns);
    }

    fn schedule(&self) -> MutexGuard<'_, StartSchedule> {
        self.schedule.lock().expect("schedule")
    }

    fn push_event(&self, _event: RunEvent) {}

    fn held(&self) -> Option<Under> {
        self.holds.get().map(Under::test)
    }

    fn held_by(&self, _: bool) -> Option<HeldBy> {
        self.held_by.get().map(HeldBy::test)
    }

    fn yield_to(&self, _by: &HeldBy) {
        self.yielded.set(self.yielded.get() + 1);
        self.taken_over.set(true);
    }

    fn taken_over(&self) -> bool {
        self.taken_over.get()
    }

    fn waits_for(&self, skip: Option<&Skip>, shadow: bool) -> Option<String> {
        self.asked_why.set(self.asked_why.get() + 1);
        Some(format!("{:?} {shadow}", skip.map(|s| &s.waiting)))
    }

    fn observe(&self) -> Result<(Observation, i64), ObserveError> {
        if self.undecodable.get() {
            return Err(ObserveError::Decode {
                entry: "arm".into(),
                source: SessionError::Closed,
            });
        }
        if let Some(skip) = self.skip.borrow().clone() {
            return Err(ObserveError::Skipped(skip));
        }
        let meta = Snapshot {
            inputs: Vec::new(),
            skew_ns: 0,
            based_on: Vec::new(),
        };
        let observation = Observation {
            values: Vec::new(),
            meta,
        };
        Ok((observation, self.now.get()))
    }

    fn gone(&self) -> Vec<String> {
        self.gone.borrow().clone()
    }

    fn recover(&self) {
        self.recovered.borrow_mut().push(self.now.get());
    }

    fn want_leases(&self) {
        self.wanted.set(self.wanted.get() + 1);
    }

    fn report_held(&self, _reported: &mut Vec<ParticipantId>) {}

    fn report_parked(&self, _reported: &mut Vec<String>) {}

    fn pack(
        &self,
        _values: &[(String, Value)],
        _based_on: &[InputRange],
        _snapshot_ns: i64,
    ) -> Result<Vec<Packed>, SendError> {
        if self.unpackable.get() {
            return Err(SendError::Value("does not fit".into()));
        }
        Ok(Vec::new())
    }

    fn publish(&self, _packed: &[Packed], under: &Under) -> Result<Option<Vec<Sent>>, SendError> {
        if self.held().as_ref() != Some(under) {
            return Ok(None);
        }
        self.published.set(self.published.get() + 1);
        Ok(Some(vec![Sent::Seq(self.published.get())]))
    }

    fn report_clock_refusals(&self, _refused: &mut Vec<ChannelId>) {}
}

#[derive(Default)]
struct Model<'w> {
    world: Option<&'w World>,
    inference_ns: i64,
    starts: Vec<i64>,
    shadow: Vec<bool>,
    idles: u32,
    /// The token its parts are leased under once it predicted.
    regrants: Option<u64>,
    fails: Option<&'static str>,
}

impl<'w> Model<'w> {
    fn new(world: &'w World) -> Self {
        Self {
            world: Some(world),
            ..Self::default()
        }
    }

    fn failing(&self, hook: &'static str) -> Result<(), &'static str> {
        if self.fails == Some(hook) {
            Err(hook)
        } else {
            Ok(())
        }
    }
}

impl Predictor for Model<'_> {
    type Error = &'static str;

    fn predict(
        &mut self,
        _observation: Observation,
        snapshot_ns: i64,
    ) -> Result<Vec<(String, Value)>, Self::Error> {
        self.starts.push(snapshot_ns);
        let mut action = 0.5;
        if let Some(world) = self.world {
            world.now.set(world.now.get() + self.inference_ns);
            if let Some(token) = self.regrants {
                world.holds.set(Some(token));
            }
            if world.not_finite.get() {
                action = f64::NAN;
            }
        }
        let action = Tensor::from_f64(crate::wire::DType::F64, vec![1], &[action]);
        self.failing("predict")
            .map(|()| vec![("arm".into(), Value::Tensor(action))])
    }

    fn idle(&mut self) -> Result<(), Self::Error> {
        self.idles += 1;
        self.failing("idle")
    }

    fn step(&mut self, step: &Step) -> Result<(), Self::Error> {
        self.shadow.push(step.shadow);
        self.failing("step")
    }
}

fn run_loop() -> RunLoop {
    RunLoop::new(1, None, false, None)
}

fn said<E: Debug>(next: &Next<E>) -> String {
    match next {
        Next::Sleep(wake) => format!("sleep {}ms", (wake - T0) / MS),
        Next::Started => "started".into(),
        Next::Skipped => "skipped".into(),
        Next::Done(Ok(())) => "done".into(),
        Next::Done(Err(err)) => format!("{err:?}"),
    }
}

fn step(state: &mut RunLoop, world: &World, model: &mut Model) -> String {
    said(&state.step(world, model, &|| world.now.get()))
}

fn next_start(state: &mut RunLoop, world: &World, model: &mut Model) -> (String, i64) {
    loop {
        let at = (world.now.get() - T0) / MS;
        match state.step(world, model, &|| world.now.get()) {
            Next::Sleep(wake) => world.now.set(wake),
            other => return (said(&other), at),
        }
    }
}

fn ms(starts: &[i64]) -> Vec<i64> {
    starts.iter().map(|t| (t - T0) / MS).collect()
}

#[test]
fn starts_land_on_the_replan_grid_with_an_idle_every_slice() {
    let world = World::new(10.0);
    let mut model = Model {
        inference_ns: 30 * MS,
        ..Model::new(&world)
    };
    let mut state = RunLoop::new(1, Some(T0 + 450 * MS), false, None);
    let mut wakes = Vec::new();
    let result = state.drive(&world, &mut model, &|| world.now.get(), |wake| {
        wakes.push((wake - T0) / MS);
        world.now.set(wake);
    });
    assert!(result.is_ok());
    assert_eq!(ms(&model.starts), [0, 100, 200, 300, 400]);
    assert_eq!(wakes[..4], [50, 70, 90, 100]);
    assert_eq!(wakes.last(), Some(&450));
    assert_eq!(model.idles, 17);
    assert_eq!(world.skipped(SkipReason::Busy), 0);
}

#[test]
fn a_late_wake_starts_once_on_the_slot_it_falls_in() {
    let world = World::new(10.0);
    let mut model = Model::new(&world);
    let mut state = run_loop();
    assert_eq!(step(&mut state, &world, &mut model), "started");
    assert_eq!(step(&mut state, &world, &mut model), "sleep 20ms");
    world.now.set(T0 + 450 * MS);
    assert_eq!(step(&mut state, &world, &mut model), "started");
    assert_eq!(step(&mut state, &world, &mut model), "sleep 470ms");
    assert_eq!(next_start(&mut state, &world, &mut model).1, 500);
    assert_eq!(ms(&model.starts), [0, 450, 500]);
    assert_eq!(world.skipped(SkipReason::Busy), 3);
}

#[test]
fn an_inference_past_its_slots_counts_them_busy_and_starts_on_the_next() {
    let world = World::new(10.0);
    let mut model = Model {
        inference_ns: 250 * MS,
        ..Model::new(&world)
    };
    let mut state = run_loop();
    assert_eq!(next_start(&mut state, &world, &mut model).1, 0);
    assert_eq!(world.skipped(SkipReason::Busy), 2);
    assert_eq!(next_start(&mut state, &world, &mut model).1, 300);
}

#[test]
fn a_moved_phase_shifts_the_next_start() {
    let world = World::new(10.0);
    let mut model = Model::new(&world);
    let mut state = RunLoop::new(1, None, false, Some(PhaseAlign::new(0, 100 * MS)));
    assert_eq!(next_start(&mut state, &world, &mut model).1, 0);
    state.phase.as_mut().expect("phase").offset_ns = 5 * MS;
    assert_eq!(next_start(&mut state, &world, &mut model).1, 105);
    assert_eq!(world.offset.get(), 5 * MS);
}

#[test]
fn starts_are_skipped_while_a_publisher_is_gone_and_resume_on_the_grid() {
    let world = World::new(10.0);
    let mut model = Model::new(&world);
    let mut state = run_loop();
    assert_eq!(
        next_start(&mut state, &world, &mut model),
        ("started".into(), 0)
    );
    *world.skip.borrow_mut() = Some(Skip {
        waiting: vec!["arm".into()],
        ..Skip::default()
    });
    *world.gone.borrow_mut() = vec!["arm".into()];
    for at in [100, 200] {
        assert_eq!(
            next_start(&mut state, &world, &mut model),
            ("skipped".into(), at)
        );
    }
    assert_eq!(world.skipped(SkipReason::PublisherGone), 2);
    *world.skip.borrow_mut() = None;
    world.gone.borrow_mut().clear();
    assert_eq!(
        next_start(&mut state, &world, &mut model),
        ("started".into(), 300)
    );
}

#[test]
fn the_first_start_comes_as_soon_as_the_inputs_are_warm_and_the_lease_held() {
    let world = World::new(1.0);
    world.holds.set(None);
    *world.skip.borrow_mut() = Some(Skip {
        waiting: vec!["arm".into()],
        ..Skip::default()
    });
    let mut model = Model::new(&world);
    let mut state = run_loop();
    while world.now.get() < T0 + 70 * MS {
        next_start(&mut state, &world, &mut model);
    }
    assert_eq!(world.wanted.get(), 0, "no lease wanted before the inputs");
    *world.skip.borrow_mut() = None;
    assert_eq!(next_start(&mut state, &world, &mut model).0, "skipped");
    assert!(world.wanted.get() > 0);
    world.holds.set(Some(1));
    assert_eq!(
        next_start(&mut state, &world, &mut model),
        ("started".into(), 90)
    );
    assert_eq!(next_start(&mut state, &world, &mut model).1, 1090);
    assert_eq!(world.skipped(SkipReason::Waiting), 1);
}

#[test]
fn a_run_with_no_start_says_once_what_it_waits_for_and_again_as_it_ends() {
    let world = World::new(10.0);
    *world.skip.borrow_mut() = Some(Skip {
        waiting: vec!["arm".into()],
        ..Skip::default()
    });
    let mut model = Model::new(&world);
    let mut state = run_loop();
    while world.now.get() < T0 + 2_900 * MS {
        next_start(&mut state, &world, &mut model);
    }
    assert_eq!(world.asked_why.get(), 0);
    let waited = Some(r#"Some(["arm"]) false"#);
    assert_eq!(state.waited(&world).as_deref(), waited, "as it ends");
    world.asked_why.set(0);
    while world.now.get() < T0 + 9_000 * MS {
        next_start(&mut state, &world, &mut model);
    }
    assert_eq!(world.asked_why.get(), 1);
    assert_eq!(state.waited(&world).as_deref(), waited);
    *world.skip.borrow_mut() = None;
    assert_eq!(next_start(&mut state, &world, &mut model).0, "started");
    assert_eq!(state.waited(&world), None);
}

#[test]
fn a_skip_counts_under_the_cache_reason_unless_its_publisher_is_gone() {
    let cases = [
        (
            Skip {
                waiting: vec!["eyes".into()],
                ..Skip::default()
            },
            SkipReason::Waiting,
        ),
        (
            Skip {
                waiting: vec!["arm".into()],
                ..Skip::default()
            },
            SkipReason::PublisherGone,
        ),
        (
            Skip {
                stale: vec!["eyes".into()],
                ..Skip::default()
            },
            SkipReason::StaleInput,
        ),
        (
            Skip {
                stale: vec!["arm".into()],
                ..Skip::default()
            },
            SkipReason::PublisherGone,
        ),
        (
            Skip {
                gaps: vec!["arm".into()],
                ..Skip::default()
            },
            SkipReason::WindowGap,
        ),
    ];
    for (skip, reason) in cases {
        let world = World::new(10.0);
        *world.gone.borrow_mut() = vec!["arm".into()];
        *world.skip.borrow_mut() = Some(skip.clone());
        let mut model = Model::new(&world);
        assert_eq!(step(&mut run_loop(), &world, &mut model), "skipped");
        assert_eq!(world.skipped(reason), 1, "{skip:?}");
        assert_eq!(world.stats().skipped.iter().sum::<u64>(), 1, "{skip:?}");
    }
}

#[test]
fn a_window_gap_asks_history_at_most_every_100ms() {
    let world = World::new(50.0);
    let mut model = Model::new(&world);
    let mut state = run_loop();
    *world.skip.borrow_mut() = Some(Skip {
        gaps: vec!["arm".into()],
        ..Skip::default()
    });
    let at: Vec<i64> = (0..13)
        .map(|_| next_start(&mut state, &world, &mut model).1)
        .collect();
    assert_eq!(at[..4], [0, 10, 20, 30]);
    assert_eq!(ms(&world.recovered.borrow()), [0, 100]);
}

#[test]
fn an_undecodable_sample_skips_the_start() {
    let world = World::new(10.0);
    world.undecodable.set(true);
    let mut model = Model::new(&world);
    assert_eq!(step(&mut run_loop(), &world, &mut model), "skipped");
    assert_eq!(world.skipped(SkipReason::Decode), 1);
    assert!(model.starts.is_empty());
}

#[test]
fn a_commanding_start_without_a_lease_is_skipped_as_parked_or_unleased() {
    let world = World::new(10.0);
    let mut model = Model::new(&world);
    let mut state = run_loop();
    assert_eq!(
        next_start(&mut state, &world, &mut model),
        ("started".into(), 0)
    );
    world.holds.set(None);
    world.taken_over.set(true);
    assert_eq!(
        next_start(&mut state, &world, &mut model),
        ("skipped".into(), 100)
    );
    assert_eq!(world.skipped(SkipReason::Parked), 1);
    world.taken_over.set(false);
    assert_eq!(
        next_start(&mut state, &world, &mut model),
        ("skipped".into(), 200)
    );
    assert_eq!(world.skipped(SkipReason::NoLease), 1);
    assert_eq!(world.published.get(), 1);
    assert_eq!(world.stats().chunks_sent, 1);
    assert_eq!(model.shadow, [false]);
}

#[test]
fn a_chunk_is_dropped_when_the_leases_changed_while_the_model_predicted() {
    let world = World::new(10.0);
    let mut model = Model::new(&world);
    let mut state = run_loop();
    model.regrants = Some(2);
    assert_eq!(next_start(&mut state, &world, &mut model).0, "started");
    assert_eq!(world.published.get(), 0);
    assert_eq!(world.stats().dropped(DropReason::LeaseChanged), 1);
    assert_eq!(next_start(&mut state, &world, &mut model).0, "started");
    assert_eq!(world.published.get(), 1);
    assert_eq!(world.stats().chunks_sent, 1);
}

#[test]
fn a_chunk_with_a_value_that_is_not_finite_is_dropped_and_the_run_goes_on() {
    let world = World::new(10.0);
    world.not_finite.set(true);
    world.unpackable.set(true);
    let mut model = Model::new(&world);
    let mut state = run_loop();
    assert_eq!(next_start(&mut state, &world, &mut model).0, "started");
    assert_eq!(world.published.get(), 0);
    assert_eq!(world.stats().dropped(DropReason::NotFinite), 1);
    world.not_finite.set(false);
    world.unpackable.set(false);
    assert_eq!(next_start(&mut state, &world, &mut model).0, "started");
    assert_eq!(world.published.get(), 1);
}

#[test]
fn a_run_that_waits_behind_nobody_ends_when_its_equal_holds_a_part() {
    for started in [false, true] {
        for higher in [false, true] {
            let world = World::new(10.0);
            let mut model = Model::new(&world);
            let mut state = run_loop();
            state.refuse_held = true;
            if started {
                assert_eq!(next_start(&mut state, &world, &mut model).0, "started");
            }
            world.holds.set(None);
            world.held_by.set(Some(higher));
            let (next, _) = next_start(&mut state, &world, &mut model);
            if started && higher {
                assert_eq!((next.as_str(), world.yielded.get()), ("skipped", 1));
                assert_eq!(world.skipped(SkipReason::Parked), 1);
                // The higher class let go, and an equal took the part before this run did.
                world.held_by.set(Some(false));
                let (next, _) = next_start(&mut state, &world, &mut model);
                assert!(next.contains("arm is held by someone"), "{next}");
            } else {
                assert!(next.starts_with("Rebind("), "{next}");
                assert!(next.contains("arm is held by someone"), "{next}");
            }
        }
    }
}

#[test]
fn a_shadow_run_wants_no_lease_and_publishes_nothing_even_with_one_held() {
    let world = World::new(10.0);
    let mut model = Model::new(&world);
    let mut state = RunLoop::new(1, None, true, None);
    for held in [None, Some(1), Some(1)] {
        world.holds.set(held);
        assert_eq!(next_start(&mut state, &world, &mut model).0, "started");
    }
    assert_eq!(model.shadow, [true; 3]);
    assert_eq!(world.stats().shadow_predictions, 3);
    assert_eq!((world.wanted.get(), world.published.get()), (0, 0));
}

#[test]
fn the_run_ends_on_a_halt_before_a_due_start() {
    let halts = [
        (Halt::Stopped, "done"),
        (Halt::Lost(Reason::new(ReasonCode::RobotLost)), "Lost("),
        (
            Halt::Rebind("arm came back changed".into()),
            "Rebind(\"arm came back changed\")",
        ),
    ];
    for (halt, ends) in halts {
        let world = World::new(10.0);
        *world.halt.borrow_mut() = Some(halt);
        let mut model = Model::new(&world);
        let end = step(&mut run_loop(), &world, &mut model);
        assert!(end.starts_with(ends), "{end}");
        assert!(model.starts.is_empty());
        assert_eq!(world.stats().starts, 0);
    }
}

#[test]
fn the_run_ends_at_its_duration_with_the_last_sleep_cut_to_it() {
    let world = World::new(10.0);
    let mut model = Model::new(&world);
    let mut state = RunLoop::new(1, Some(T0 + 10 * MS), false, None);
    assert_eq!(step(&mut state, &world, &mut model), "started");
    assert_eq!(step(&mut state, &world, &mut model), "sleep 10ms");
    world.now.set(T0 + 10 * MS);
    assert_eq!(step(&mut state, &world, &mut model), "done");
}

#[test]
fn a_failing_model_hook_ends_the_run() {
    for hook in ["predict", "step", "idle"] {
        let world = World::new(10.0);
        let mut model = Model {
            fails: Some(hook),
            ..Model::new(&world)
        };
        let result = run_loop().drive(&world, &mut model, &|| world.now.get(), |wake| {
            world.now.set(wake);
        });
        assert!(
            matches!(result, Err(RunError::Predict(h)) if h == hook),
            "{hook}"
        );
        assert_eq!(ms(&model.starts), [0], "{hook}");
        assert_eq!(world.stats().completions, 1, "{hook}");
    }
}

#[test]
fn an_output_that_does_not_pack_ends_the_run_as_a_send_error() {
    let world = World::new(10.0);
    world.unpackable.set(true);
    let mut model = Model::new(&world);
    let end = step(&mut run_loop(), &world, &mut model);
    assert_eq!(end, "Send(Value(\"does not fit\"))");
    assert_eq!(world.stats().send_errors, 1);
    assert_eq!(world.published.get(), 0);
}
