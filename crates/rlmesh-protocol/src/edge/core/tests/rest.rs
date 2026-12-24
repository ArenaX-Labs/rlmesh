use super::*;

impl Fixture {
    fn joints() -> Self {
        Self::with(EdgeConfig::default(), true, &["cmd"], None)
    }

    fn drive(&mut self, at: i64) {
        let lease = self.grant("controller", at);
        self.publish(at);
        let chunk = self.chunk("controller", &lease, at as u64 + 1, at, 1);
        self.accept(chunk, at).expect("accept");
        assert!(self.tick(at).action.is_some());
    }

    fn rest(&self) -> Rest {
        self.edge.rests().next().expect("a part").1
    }

    fn says(&mut self, at: i64) -> (EdgeMode, Option<bool>, bool) {
        let applied = self.tick(at).applied[0].applied;
        let standing = self.edge.standing().next().is_some();
        (applied.mode, applied.made_safe, standing)
    }
}

const STOP: Option<ReasonCode> = Some(ReasonCode::EstopLocal);

#[test]
fn an_estop_is_confirmed_once_the_parts_own_safe_function_worked() {
    let mut f = Fixture::joints();
    let cmd = f.ch("cmd");
    f.edge.reports_safe(true);
    f.drive(0);
    f.edge.made_safe(cmd, true);

    f.edge.set_local_estop(STOP);
    let asked = (EdgeMode::Estop, Some(false), true);
    assert_eq!(
        f.says(MS),
        asked,
        "what worked before the stop does not count"
    );
    assert_eq!(f.edge.made_safe(cmd, false), None);
    assert_eq!(f.says(2 * MS), asked);
    assert_eq!(f.rest(), Rest::Moving);
    let confirmed = f.edge.made_safe(cmd, true).map(|s| s.applied);
    assert_eq!(confirmed.and_then(|a| a.made_safe), Some(true));
    assert_eq!(f.says(3 * MS), (EdgeMode::Estop, Some(true), false));
    assert_eq!(f.rest(), Rest::Safe);

    f.edge.set_local_estop(None);
    f.tick(4 * MS);
    f.edge.set_local_estop(STOP);
    assert_eq!(f.says(5 * MS), asked, "the next stop asks again");
}

#[test]
fn an_estop_asks_for_a_part_that_no_command_moved() {
    let mut f = Fixture::joints();
    f.publish(0);
    f.edge.reports_safe(true);
    assert_eq!(f.says(0), (EdgeMode::Idle, Some(false), false));
    f.edge.set_local_estop(STOP);
    assert_eq!(f.says(MS), (EdgeMode::Estop, Some(false), true));
}

#[test]
fn a_loop_that_does_not_report_is_told_and_nothing_more_is_known() {
    let mut f = Fixture::joints();
    assert_eq!(f.rest(), Rest::Untouched);
    f.drive(0);
    assert_eq!(f.rest(), Rest::Moving);
    f.edge.set_local_estop(STOP);
    assert_eq!(f.says(MS), (EdgeMode::Estop, None, false));
    assert_eq!(f.rest(), Rest::Told);
    f.tick(MS);
    assert_eq!(f.rest(), Rest::Safe, "it came back");

    f.edge.reports_safe(true);
    assert_eq!(f.says(2 * MS), (EdgeMode::Estop, Some(false), true));
    f.edge.reports_safe(false);
    assert_eq!(f.says(3 * MS), (EdgeMode::Estop, None, false));
}

#[test]
fn a_part_keeps_moving_until_its_reporting_loop_made_it_safe() {
    let mut f = Fixture::joints();
    let cmd = f.ch("cmd");
    f.edge.reports_safe(true);
    f.drive(0);
    let dry = f.tick(100 * MS);
    assert!(dry.safe_behavior.is_some());
    assert_eq!(f.rest(), Rest::Moving, "it was only told");
    f.edge.made_safe(cmd, true);
    assert_eq!(f.rest(), Rest::Safe);
}

#[test]
fn an_edge_that_replaces_another_knows_what_it_knew() {
    let (mut before, mut next) = (Fixture::joints(), Fixture::joints());
    before.edge.reports_safe(true);
    before.drive(0);
    before.edge.made_safe(before.ch("cmd"), true);
    next.edge.carry(&before.edge, Some);
    assert_eq!(next.rest(), Rest::Safe);
    before.drive(MS);
    next.edge.carry(&before.edge, Some);
    assert_eq!(next.rest(), Rest::Moving);
    next.edge.set_local_estop(STOP);
    assert_eq!(next.says(0), (EdgeMode::Estop, Some(false), true));
}

#[test]
fn a_command_counts_until_something_stops_it() {
    fn counts(f: &Fixture, at: i64) -> bool {
        f.edge.counts(at, f.snapshot.as_ref(), f.observed)
    }
    let driven = || {
        let mut f = Fixture::joints();
        assert!(!counts(&f, 0), "none was given");
        f.drive(0);
        assert!(counts(&f, MS));
        f
    };

    let mut f = driven();
    f.edge.set_local_estop(STOP);
    assert!(!counts(&f, MS));
    f.edge.set_local_estop(None);
    assert!(!counts(&f, MS), "a stop that was cleared is one");

    let mut f = driven();
    Fixture::run(&mut f.auth, "operator", Command::Disarm);
    f.publish(MS);
    assert!(!counts(&f, MS));
    assert!(f.tick(2 * MS).action.is_some(), "it holds its last target");
    assert!(counts(&f, 2 * MS), "which was given after the disarm");

    let f = driven();
    assert!(!counts(&f, 2 * GRACE), "its lease has run out");

    let mut f = driven();
    f.edge.woke();
    assert!(!counts(&f, MS));

    let mut f = driven();
    f.edge.retire();
    assert!(!counts(&f, MS));
}

#[test]
fn a_command_that_never_went_out_is_not_what_a_hold_repeats() {
    let held = |back: bool| {
        let mut f = Fixture::joints();
        let lease = f.grant("controller", 0);
        f.publish(0);
        let chunk = f.chunk("controller", &lease, 1, 0, 2);
        f.accept(chunk, 0).expect("accept");
        assert_eq!(f.tick(0).action.expect("the first").index, 0);
        let mut at = 0;
        while f.tick(at).action.expect("it drives").index == 0 {
            at += MS;
        }
        if back {
            f.edge.take_back();
            f.edge.take_back();
        }
        Fixture::run(&mut f.auth, "operator", Command::Disarm);
        f.publish(at);
        f.tick(at).action.expect("it holds").index
    };
    assert_eq!(held(false), 1);
    assert_eq!(held(true), 0);
}
