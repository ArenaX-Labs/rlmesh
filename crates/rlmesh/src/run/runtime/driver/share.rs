//! When a run's copies wait for each other, so that one predict serves them all. No IO and no
//! clock: every time is given, in seconds since the run began.

use std::collections::{BTreeSet, VecDeque};

/// How much sooner, in all, the copies must have their actions for a wait to be worth it.
const WORTH: f64 = 1.1;

/// The shortest predict worth a wait: the timer that ends one rounds up to the millisecond.
const SHORTEST: f64 = 2e-3;

#[derive(Default)]
struct Copied {
    /// When it got the action it is away with. `None` for one that is not expected back soon:
    /// it is resetting, or never had an action.
    left: Option<f64>,
    /// Its last trips from an action to the next observation.
    trips: Vec<f64>,
}

/// What a run learned about its copies and its model.
pub(super) struct Sharing {
    copies: Vec<Copied>,
    /// The rows and the time of the last predicts, without the first of each batch size: a model
    /// may compile then.
    costs: VecDeque<(usize, f64)>,
    sizes: BTreeSet<usize>,
    held_since: Option<f64>,
}

impl Sharing {
    pub(super) fn new(copies: usize) -> Self {
        Self {
            copies: (0..copies).map(|_| Copied::default()).collect(),
            costs: VecDeque::new(),
            sizes: BTreeSet::new(),
            held_since: None,
        }
    }

    /// `copy` has its action.
    pub(super) fn leaves(&mut self, copy: usize, now: f64) {
        self.copies[copy].left = Some(now);
    }

    /// `copy` is ready for its next predict, also while the model is busy.
    pub(super) fn returns(&mut self, copy: usize, now: f64) {
        let copy = &mut self.copies[copy];
        if let Some(left) = copy.left.take() {
            copy.trips.push(now - left);
            if copy.trips.len() > 3 {
                copy.trips.remove(0);
            }
        }
    }

    /// `copy` starts an episode: how long its reset takes says nothing about its steps.
    pub(super) fn resets(&mut self, copy: usize) {
        self.copies[copy].left = None;
    }

    pub(super) fn predicted(&mut self, rows: usize, took: f64) {
        if !self.sizes.insert(rows) {
            self.costs.push_back((rows, took));
            if self.costs.len() > 16 {
                self.costs.pop_front();
            }
        }
    }

    /// A predict's fixed time, and its time per row, from the smallest and the largest batch.
    fn cost(&self) -> Option<(f64, f64)> {
        // The shortest of a size: a longer one waited for something else.
        let shortest = |a: (usize, f64), b: (usize, f64)| if b.1 < a.1 { b } else { a };
        let sized = |rows| {
            self.costs
                .iter()
                .copied()
                .filter(move |cost| cost.0 == rows)
        };
        let few = self.costs.iter().map(|cost| cost.0).min()?;
        let many = self.costs.iter().map(|cost| cost.0).max()?;
        let (_, short) = sized(few).reduce(shortest)?;
        let (_, long) = sized(many).reduce(shortest)?;
        let short = short.min(long);
        let per_row = (long - short) / (many - few).max(1) as f64;
        Some(((short - per_row * few as f64).max(0.0), per_row))
    }

    /// Since when the ready copies wait, if they do.
    pub(super) fn held_since(&self) -> Option<f64> {
        self.held_since
    }

    /// Whether the copies `ready` for a predict, with the model free, wait for some of those
    /// `out` stepping: until when, or `None` to predict now.
    pub(super) fn wait(&mut self, now: f64, ready: &[usize], out: &[usize]) -> Option<f64> {
        let until = self.worth_waiting(now, ready, out);
        self.held_since = until.and(self.held_since.or(Some(now)));
        until
    }

    fn worth_waiting(&self, now: f64, ready: &[usize], out: &[usize]) -> Option<f64> {
        let (fixed, per_row) = self.cost()?;
        let time = |rows: usize| fixed + per_row * rows as f64;
        let trip = |copy: &usize| self.copies[*copy].trips.iter().copied().reduce(f64::max);
        let (one, alone, waiting) = (time(1), time(ready.len()), ready.len() as f64);
        let limit = self.held_since.unwrap_or(now) + one;
        // A clock that rounds down may wake a moment before it.
        if one < SHORTEST || now + 1e-6 >= limit {
            return None;
        }
        let mut due: Vec<f64> = out
            .iter()
            .filter_map(|copy| {
                let left = self.copies[*copy].left?;
                let away = left + trip(copy)? - now;
                // One that is late may be stuck: it is given up soon.
                (away > -one / 4.0).then_some(away.abs())
            })
            .collect();
        due.sort_by(f64::total_cmp);
        let mut trips: Vec<f64> = ready.iter().filter_map(trip).collect();
        trips.sort_by(f64::total_cmp);
        let mut trips = trips.iter().peekable();
        let (mut coming, mut behind, mut trips_of_behind) = (0.0, 0.0, 0.0);
        let (mut best, mut until) = (0.0, None);
        for (more, wait) in (1..).zip(&due) {
            // The sum over the copies of the time until each has its action. Apart, those out now
            // get theirs in a second predict, and a ready one that is back before its end is behind.
            let later = time(more);
            coming += wait.max(alone);
            while let Some(trip) = trips.next_if(|trip| **trip < later) {
                behind += 1.0;
                trips_of_behind += trip;
            }
            let second = (more as f64 + behind) * later - trips_of_behind;
            let apart = waiting * alone + coming + second;
            let together = (waiting + more as f64) * (wait + time(ready.len() + more));
            if apart - together > best && apart > together * WORTH {
                best = apart - together;
                until = Some((now + wait.max(one / 16.0)).min(limit));
            }
        }
        until
    }
}

#[cfg(test)]
mod tests;
