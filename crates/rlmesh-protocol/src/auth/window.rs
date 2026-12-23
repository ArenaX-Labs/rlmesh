use alloc::collections::BTreeMap;

pub const REQUEST_WINDOW: u64 = 64;

#[derive(Debug, PartialEq, Eq)]
pub enum Admit<'a, R> {
    /// Apply the verb once, then `complete` it.
    Execute,
    Done(&'a R),
    /// It joins the running operation and gets its one reply.
    Pending,
    /// Below the window: never applied.
    Expired,
}

/// The host applies verbs one at a time; only a grant stays pending past its turn, while its robots
/// install its keys.
#[derive(Debug)]
pub struct RequestWindow<R> {
    floor: u64,
    done: BTreeMap<u64, R>,
    pending: alloc::collections::BTreeSet<u64>,
}

impl<R> Default for RequestWindow<R> {
    fn default() -> Self {
        Self {
            floor: 1,
            done: BTreeMap::new(),
            pending: alloc::collections::BTreeSet::new(),
        }
    }
}

impl<R> RequestWindow<R> {
    pub fn admit(&mut self, id: u64) -> Admit<'_, R> {
        if id < self.floor {
            return Admit::Expired;
        }
        if id - self.floor >= REQUEST_WINDOW {
            self.floor = id - (REQUEST_WINDOW - 1);
            self.done = self.done.split_off(&self.floor);
        }
        if self.pending.contains(&id) {
            return Admit::Pending;
        }
        match self.done.get(&id) {
            Some(reply) => Admit::Done(reply),
            None => Admit::Execute,
        }
    }

    pub fn begin(&mut self, id: u64) {
        self.pending.insert(id);
    }

    pub fn complete(&mut self, id: u64, reply: R) {
        self.pending.remove(&id);
        if id >= self.floor {
            self.done.insert(id, reply);
        }
    }
}
