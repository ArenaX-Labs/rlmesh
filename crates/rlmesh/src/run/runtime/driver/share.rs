//! When a run's copies wait for each other, so that one predict serves them all. No IO and no
//! clock: every time is given, in seconds since the run began.

use std::collections::BTreeMap;

/// How much sooner, in all, the copies must have their actions for a wait to be worth it.
const WORTH: f64 = 1.1;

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
    /// The shortest predict of each batch size. A size's first is left out (`None`): a model may
    /// compile then.
    costs: BTreeMap<usize, Option<f64>>,
    held_since: Option<f64>,
}

impl Sharing {
    pub(super) fn new(copies: usize) -> Self {
        Self {
            copies: (0..copies).map(|_| Copied::default()).collect(),
            costs: BTreeMap::new(),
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
        self.costs
            .entry(rows)
            .and_modify(|cost| *cost = Some(cost.map_or(took, |cost| cost.min(took))))
            .or_insert(None);
    }

    /// A predict's fixed time, and its time per row.
    fn cost(&self) -> Option<(f64, f64)> {
        let mut known = self
            .costs
            .iter()
            .filter_map(|(rows, cost)| Some((*rows, (*cost)?)));
        let (few, short) = known.next()?;
        let (many, long) = known.next_back().unwrap_or((few, short));
        let short = short.min(long);
        let per_row = (long - short) / (many - few).max(1) as f64;
        Some(((short - per_row * few as f64).max(0.0), per_row))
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
        if now + 1e-6 >= limit {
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
        let trips: Vec<f64> = ready.iter().filter_map(trip).collect();
        let (mut best, mut until) = (0.0, None);
        for (more, wait) in (1..).zip(&due) {
            // The sum over the copies of the time until each has its action.
            let later = time(more);
            let behind: f64 = trips.iter().map(|trip| (later - trip).max(0.0)).sum();
            let coming: f64 = due[..more].iter().map(|away| away.max(alone) + later).sum();
            let apart = waiting * alone + coming + behind;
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
