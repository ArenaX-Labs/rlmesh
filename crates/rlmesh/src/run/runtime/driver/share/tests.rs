use super::*;

const MS: f64 = 1e-3;

/// A run that learned a predict takes `fixed` plus `per_row` a row, in milliseconds.
fn learned(copies: usize, (fixed, per_row): (f64, f64)) -> Sharing {
    let mut sharing = Sharing::new(copies);
    for rows in [1, 1, 8, 8] {
        sharing.predicted(rows, (fixed + per_row * rows as f64) * MS);
    }
    sharing
}

#[test]
fn a_ready_copy_waits_only_for_one_that_comes_soon_and_is_worth_it() {
    const GPU: (f64, f64) = (20.0, 0.0);
    // Per copy that is out: how long ago it left, and its last trip, in milliseconds.
    type Out = &'static [(f64, Option<f64>)];
    type Row = (&'static str, (f64, f64), Out, Option<f64>);
    let rows: [Row; 12] = [
        (
            "two come in a moment",
            GPU,
            &[(4.0, Some(6.0)), (4.0, Some(7.0))],
            Some(3.0),
        ),
        (
            "the second takes too long",
            GPU,
            &[(4.0, Some(6.0)), (4.0, Some(90.0))],
            Some(2.0),
        ),
        ("a slow one", GPU, &[(1.0, Some(100.0))], None),
        (
            "nobody steps: finished, failed, closed or resetting",
            GPU,
            &[],
            None,
        ),
        ("one whose trip is not known yet", GPU, &[(1.0, None)], None),
        ("one a little late", GPU, &[(9.0, Some(6.0))], Some(3.0)),
        (
            "one so late that it may be stuck",
            GPU,
            &[(12.0, Some(6.0))],
            None,
        ),
        (
            "no more than a tenth sooner",
            GPU,
            &[(0.0, Some(16.0))],
            None,
        ),
        (
            "a model that takes rows one by one",
            (0.0, 20.0),
            &[(4.0, Some(6.0))],
            None,
        ),
        (
            "a model that mostly does",
            (4.0, 16.0),
            &[(4.0, Some(6.0))],
            None,
        ),
        (
            "a model of 5 ms, 6 ms away",
            (5.0, 0.0),
            &[(0.0, Some(6.0))],
            None,
        ),
        (
            "a fast model, 1 ms away",
            (5.0, 0.0),
            &[(5.0, Some(6.0))],
            Some(1.0),
        ),
    ];
    let now = 1.0;
    for (case, model, out, waits) in rows {
        let mut sharing = learned(1 + out.len(), model);
        for (copy, (gone, trip)) in (1..).zip(out) {
            sharing.leaves(copy, now - gone * MS);
            sharing.copies[copy]
                .trips
                .extend(trip.map(|trip| trip * MS));
        }
        let others: Vec<usize> = (1..=out.len()).collect();
        let waited = sharing
            .wait(now, &[0], &others)
            .map(|until| (until - now) / MS);
        let near = match (waited, waits) {
            (Some(waited), Some(waits)) => (waited - waits).abs() < 1e-6,
            (waited, waits) => waited == waits,
        };
        assert!(near, "{case}: {waited:?}, not {waits:?}");
    }
}

#[test]
fn a_wait_ends_after_one_predict_whoever_is_still_expected() {
    let mut sharing = learned(2, (20.0, 0.0));
    let mut now = 1.0;
    let began = now;
    loop {
        sharing.leaves(1, now);
        sharing.copies[1].trips = vec![5.0 * MS];
        let Some(until) = sharing.wait(now, &[0], &[1]) else {
            break;
        };
        assert!(until > now && until <= began + 20.0 * MS + 1e-9, "{until}");
        now = until;
    }
    assert!(now > began + 19.0 * MS, "{now}");
}

#[test]
fn a_reset_is_no_trip_and_a_sizes_first_predict_is_no_cost() {
    let mut sharing = learned(2, (20.0, 0.0));
    sharing.leaves(1, 0.0);
    sharing.resets(1);
    sharing.returns(1, 9.0);
    assert!(sharing.copies[1].trips.is_empty());

    let mut compiles = Sharing::new(2);
    for (rows, took) in [(1, 5.0), (7, 5.0), (1, 0.02), (7, 0.02), (8, 5.0), (7, 0.9)] {
        compiles.predicted(rows, took);
    }
    let (fixed, per_row) = compiles.cost().expect("two sizes ran twice");
    assert!(
        (fixed - 0.02).abs() < 1e-9 && per_row == 0.0,
        "{fixed} {per_row}"
    );
}

/// A run of `copies` that each take `steps` steps, `step(copy, n)` milliseconds long, as events
/// on a clock of its own: its length, with the rule and without.
fn run(
    copies: usize,
    steps: usize,
    model: (f64, f64),
    step: &dyn Fn(usize, usize) -> f64,
) -> [f64; 2] {
    [true, false].map(|shares| {
        let mut sharing = Sharing::new(copies);
        let mut back: Vec<Option<f64>> = (0..copies).map(|copy| Some(copy as f64 * 0.05)).collect();
        let (mut done, mut ready) = (vec![0; copies], Vec::new());
        let (mut now, mut ends) = (0.0, 0.0);
        while !ready.is_empty() || back.iter().any(Option::is_some) {
            for (copy, back) in back.iter_mut().enumerate() {
                if let Some(at) = back.take_if(|at| *at <= now) {
                    sharing.returns(copy, at * MS);
                    ready.push(copy);
                }
            }
            let next = back.iter().flatten().copied().reduce(f64::min);
            let out: Vec<usize> = (0..copies).filter(|&copy| back[copy].is_some()).collect();
            let until = match shares && !ready.is_empty() {
                true => sharing.wait(now * MS, &ready, &out).map(|until| until / MS),
                false => None,
            };
            if ready.is_empty() || until.is_some() {
                let events = next.into_iter().chain(until);
                now = events.reduce(f64::min).expect("a copy is out").max(now);
                continue;
            }
            let took = model.0 + model.1 * ready.len() as f64;
            now += took;
            sharing.predicted(ready.len(), took * MS);
            for copy in ready.drain(..) {
                done[copy] += 1;
                if done[copy] <= steps {
                    sharing.leaves(copy, now * MS);
                    back[copy] = Some(now + step(copy, done[copy]));
                }
            }
            ends = now;
        }
        ends
    })
}

#[test]
fn even_steps_share_and_the_worst_shapes_lose_little() {
    let noise = |copy: usize, n: usize| {
        let mixed = (copy * 7919 + n * 104_729 + 17).wrapping_mul(2_654_435_761) >> 7;
        (mixed % 1000) as f64 / 1000.0
    };
    let gpu = (20.0, 0.0);
    type Step<'a> = &'a dyn Fn(usize, usize) -> f64;
    type Shape<'a> = (&'a str, usize, (f64, f64), Step<'a>, f64);
    let shapes: [Shape<'_>; 9] = [
        ("even, 8 copies", 8, gpu, &|_, _| 5.0, 0.7),
        ("even, 256 copies", 256, gpu, &|_, _| 5.0, 0.8),
        (
            "one slow copy",
            8,
            gpu,
            &|copy, _| if copy == 0 { 100.0 } else { 1.0 },
            1.0,
        ),
        (
            "1 to 40 ms, 8 copies",
            8,
            gpu,
            &|c, n| 1.0 + 39.0 * noise(c, n),
            1.1,
        ),
        (
            "1 to 40 ms, 256 copies",
            256,
            gpu,
            &|c, n| 1.0 + 39.0 * noise(c, n),
            1.1,
        ),
        (
            "own speeds, 8 copies",
            8,
            gpu,
            &|c, _| 1.0 + 59.0 * c as f64 / 7.0,
            1.1,
        ),
        (
            "own speeds, 256 copies",
            256,
            gpu,
            &|c, _| 1.0 + 59.0 * c as f64 / 255.0,
            1.1,
        ),
        (
            "a cost that grows with the rows",
            16,
            (5.0, 1.0),
            &|c, n| 1.0 + 39.0 * noise(c, n),
            1.1,
        ),
        (
            "a model that shares nothing",
            8,
            (0.0, 20.0),
            &|_, _| 15.0,
            1.001,
        ),
    ];
    for (shape, copies, model, step, at_most) in shapes {
        let [shared, apart] = run(copies, 40, model, step);
        let ratio = shared / apart;
        println!("{shape}: {ratio:.3}");
        assert!(
            ratio <= at_most,
            "{shape}: {ratio:.3} of today's {apart:.0} ms"
        );
    }
}

#[test]
fn one_odd_predict_stops_the_sharing_for_sixteen_predicts_at_most() {
    let waits = |sharing: &mut Sharing| {
        sharing.leaves(1, 1.0);
        sharing.copies[1].trips = vec![5.0 * MS];
        sharing.wait(1.0, &[0], &[1]).is_some()
    };
    // A model with a queue of its own answers one batch at once; a full batch once takes long.
    for (rows, took) in [(1, 0.1 * MS), (8, 400.0 * MS)] {
        let mut sharing = learned(2, (20.0, 0.0));
        assert!(waits(&mut sharing));
        for _ in 0..14 {
            sharing.predicted(8, 20.0 * MS);
        }
        sharing.predicted(rows, took);
        for _ in 0..16 {
            sharing.predicted(8, 20.0 * MS);
        }
        assert!(waits(&mut sharing), "{rows} rows in {took} s");
    }
}

#[test]
fn a_model_faster_than_the_timer_is_never_waited_for() {
    for (model, waits) in [(1.5, false), (3.0, true)] {
        let mut sharing = learned(2, (model, 0.0));
        sharing.leaves(1, 1.0);
        sharing.copies[1].trips = vec![0.2 * MS];
        assert_eq!(sharing.wait(1.0, &[0], &[1]).is_some(), waits, "{model} ms");
    }
}
