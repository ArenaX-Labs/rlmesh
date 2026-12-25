//! The model acts on the observation alone, so a run is a function of its seeds.

use std::sync::{Arc, Mutex};

use rlmesh::spaces::{Discrete, DiscreteOptions, Space};
use rlmesh::{Env, Flow, InfoDict, Metadata, Model, ModelOptions, RunHooks, StepEvent, Value};

#[derive(Default)]
pub struct Toy {
    seed: i64,
    t: i64,
}

impl Toy {
    pub fn new() -> Self {
        Self::default()
    }

    fn observation(&self) -> Value {
        Value::Int((self.seed * 7 + self.t * 3).rem_euclid(11))
    }
}

impl Env for Toy {
    fn observation_space(&self) -> Space {
        Discrete::new(11, DiscreteOptions::default())
            .unwrap()
            .into()
    }

    fn action_space(&self) -> Space {
        Discrete::new(3, DiscreteOptions::default()).unwrap().into()
    }

    fn id(&self) -> Option<String> {
        Some("Toy-v0".to_string())
    }

    fn reset(
        &mut self,
        seed: Option<i64>,
        _options: Option<&InfoDict>,
    ) -> rlmesh::Result<(Value, InfoDict)> {
        self.seed = seed.unwrap_or(1);
        self.t = 0;
        Ok((self.observation(), InfoDict::new()))
    }

    fn step(
        &mut self,
        action: Option<Value>,
    ) -> rlmesh::Result<(Value, f64, bool, bool, InfoDict)> {
        let Some(Value::Int(action)) = action else {
            return Err(rlmesh::Error::invalid_argument("an Int action"));
        };
        let Value::Int(seen) = self.observation() else {
            unreachable!()
        };
        self.t += 1;
        let reward = (seen * (action + 1)) as f64 / 4.0 - 0.5;
        let mut info = InfoDict::new();
        info.insert("t", Value::Int(self.t));
        Ok((
            self.observation(),
            reward,
            self.t >= 3 + self.seed.rem_euclid(3),
            false,
            info,
        ))
    }
}

/// Declares its chunk and tick rate, and notes the length of each plan it is handed.
#[derive(Default)]
pub struct Declaring {
    pub toy: Toy,
    pub chunk: Option<i64>,
    pub tick_hz: Option<f64>,
    pub plans: Arc<Mutex<Vec<usize>>>,
}

impl Env for Declaring {
    fn observation_space(&self) -> Space {
        self.toy.observation_space()
    }

    fn action_space(&self) -> Space {
        self.toy.action_space()
    }

    fn id(&self) -> Option<String> {
        self.toy.id()
    }

    fn metadata(&self) -> Option<Metadata> {
        let mut metadata = Metadata::new();
        if let Some(chunk) = self.chunk {
            metadata.insert(rlmesh::ENV_CHUNK_KEY, Value::Int(chunk));
        }
        if let Some(tick_hz) = self.tick_hz {
            metadata.insert(rlmesh::ENV_TICK_HZ_KEY, Value::Float(tick_hz));
        }
        Some(metadata)
    }

    fn reset(
        &mut self,
        seed: Option<i64>,
        options: Option<&InfoDict>,
    ) -> rlmesh::Result<(Value, InfoDict)> {
        self.toy.reset(seed, options)
    }

    fn step(
        &mut self,
        action: Option<Value>,
    ) -> rlmesh::Result<(Value, f64, bool, bool, InfoDict)> {
        self.toy.step(action)
    }

    fn plan(&mut self, actions: &[Value]) -> rlmesh::Result<()> {
        self.plans.lock().unwrap().push(actions.len());
        Ok(())
    }
}

pub fn model() -> Model {
    Model::new(
        |observation: Value| match observation {
            Value::Int(seen) => Ok(Value::Int(seen % 3)),
            other => Err(rlmesh::Error::invalid_argument(format!("{other:?}"))),
        },
        ModelOptions::default(),
    )
    .unwrap()
}

#[derive(Default)]
pub struct Steps {
    pub rows: Vec<String>,
    pub sockets: Vec<usize>,
}

impl RunHooks for Steps {
    fn on_step(&mut self, event: &StepEvent) -> rlmesh::Result<Flow> {
        self.rows.push(format!(
            "{} {:?} {} {:?} {:?} {} {}",
            event.episode,
            event.seed,
            event.step,
            event.observation,
            event.action,
            event.reward,
            event.terminated
        ));
        self.sockets.push(sockets());
        Ok(Flow::Continue)
    }
}

/// A Unix socket pair (the signal driver's) is not a link. 0 on other systems than Linux.
pub fn sockets() -> usize {
    let inet: std::collections::HashSet<String> = [
        "/proc/net/tcp",
        "/proc/net/tcp6",
        "/proc/net/udp",
        "/proc/net/udp6",
    ]
    .iter()
    .filter_map(|path| std::fs::read_to_string(path).ok())
    .flat_map(|table| {
        table
            .lines()
            .skip(1)
            .filter_map(|line| line.split_whitespace().nth(9).map(str::to_string))
            .collect::<Vec<_>>()
    })
    .collect();
    std::fs::read_dir("/proc/self/fd")
        .map(|fds| {
            fds.filter_map(Result::ok)
                .filter_map(|fd| std::fs::read_link(fd.path()).ok())
                .filter_map(|target| {
                    let target = target.to_string_lossy().into_owned();
                    let inode = target.strip_prefix("socket:[")?.strip_suffix(']')?;
                    Some(inode.to_string())
                })
                .filter(|inode| inet.contains(inode))
                .count()
        })
        .unwrap_or(0)
}

/// The driver's side only: a client in another process still retrying a port the kernel has since
/// handed to this server would count on the accepted side.
///
/// The kernel writes `/proc/net/tcp` a chunk at a time, so a read while other sockets open or close
/// can list a socket twice or miss it: sockets count once by inode, and a count stands once two
/// reads in a row agree.
pub fn links_to(port: u16) -> usize {
    let read = || -> std::collections::BTreeSet<String> {
        let held: std::collections::HashSet<String> = std::fs::read_dir("/proc/self/fd")
            .into_iter()
            .flatten()
            .filter_map(|fd| std::fs::read_link(fd.ok()?.path()).ok())
            .filter_map(|target| {
                let target = target.to_str()?;
                Some(
                    target
                        .strip_prefix("socket:[")?
                        .strip_suffix(']')?
                        .to_string(),
                )
            })
            .collect();
        ["/proc/net/tcp", "/proc/net/tcp6"]
            .iter()
            .filter_map(|path| std::fs::read_to_string(path).ok())
            .flat_map(|table| {
                table
                    .lines()
                    .skip(1)
                    .filter_map(|line| {
                        let fields: Vec<&str> = line.split_whitespace().collect();
                        let remote = fields.get(2).and_then(|r| r.rsplit(':').next());
                        let remote = remote.and_then(|p| u16::from_str_radix(p, 16).ok());
                        let inode = fields.get(9)?;
                        (remote == Some(port)
                            && fields.get(3) == Some(&"01")
                            && held.contains(*inode))
                        .then(|| (*inode).to_string())
                    })
                    .collect::<Vec<_>>()
            })
            .collect()
    };
    let mut last = read();
    for _ in 0..100 {
        let now = read();
        if now == last {
            return now.len();
        }
        last = now;
    }
    panic!("the TCP table of port {port} never read the same twice")
}
