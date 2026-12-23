use std::io::Read;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use rlmesh::env::RemoteEnvOptions;
use rlmesh::prelude::*;
use rlmesh::spaces::{self, BoxOptions, Dict, Discrete, DiscreteOptions};
use rlmesh::{DType, EnvServer, EnvServerOptions, RemoteEnv, RemoteVectorEnv, Tensor};

pub struct Counting;

static BYTES: AtomicU64 = AtomicU64::new(0);
static BLOCKS: AtomicU64 = AtomicU64::new(0);

fn counted(size: usize) {
    BYTES.fetch_add(size as u64, Ordering::Relaxed);
    BLOCKS.fetch_add(1, Ordering::Relaxed);
}

// SAFETY: every call forwards to the system allocator with the caller's own arguments.
unsafe impl std::alloc::GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        counted(layout.size());
        unsafe { std::alloc::System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: std::alloc::Layout) -> *mut u8 {
        counted(layout.size());
        unsafe { std::alloc::System.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        unsafe { std::alloc::System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: std::alloc::Layout, size: usize) -> *mut u8 {
        counted(size);
        unsafe { std::alloc::System.realloc(ptr, layout, size) }
    }
}

#[cfg(unix)]
fn cpu_ns() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: clock_gettime writes the timespec it is given.
    unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

#[cfg(not(unix))]
fn cpu_ns() -> u64 {
    0
}

pub const RUN: usize = 10;

/// What this process has spent so far, every thread included.
#[derive(Clone, Copy, Debug, Default)]
pub struct Spent {
    pub bytes: u64,
    pub blocks: u64,
    pub cpu_ns: u64,
}

impl Spent {
    pub fn now() -> Spent {
        Spent {
            bytes: BYTES.load(Ordering::Relaxed),
            blocks: BLOCKS.load(Ordering::Relaxed),
            cpu_ns: cpu_ns(),
        }
    }

    /// The window cut into disjoint runs of [`RUN`] steps: the lower median run's spend, per
    /// step. A cost every N steps shows in full at N = 1, at its average rate up to N = RUN, by
    /// phase below 2 * RUN, and not at all from there up, since then no more than half the runs
    /// hold it.
    pub fn typical(steps: &[Spent]) -> Spent {
        let field = |f: fn(&Spent) -> u64| {
            let mut runs: Vec<u64> = steps
                .as_chunks::<RUN>()
                .0
                .iter()
                .map(|run| run.iter().map(f).sum::<u64>() / RUN as u64)
                .collect();
            runs.sort_unstable();
            runs[(runs.len() - 1) / 2]
        };
        Spent {
            bytes: field(|s| s.bytes),
            blocks: field(|s| s.blocks),
            cpu_ns: field(|s| s.cpu_ns),
        }
    }

    fn since(self, start: Spent) -> Spent {
        Spent {
            bytes: self.bytes - start.bytes,
            blocks: self.blocks - start.blocks,
            cpu_ns: self.cpu_ns - start.cpu_ns,
        }
    }
}

pub struct Workload {
    pub name: String,
    pub lanes: usize,
    pub observation_space: Space,
    pub action_space: Space,
    pub observation: Value,
    pub action: Value,
    pub lane_action: Value,
    pub payload: usize,
}

fn bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 56) as u8
        })
        .collect()
}

fn dims(shape: &[usize]) -> Vec<i64> {
    shape.iter().map(|&d| d as i64).collect()
}

fn image_space(shape: &[usize]) -> Space {
    let dtype = DType::Uint8;
    spaces::Box::new(0, 255, dims(shape), BoxOptions { dtype })
        .expect("image space")
        .into()
}

fn float_space(low: f64, high: f64, shape: &[usize]) -> Space {
    spaces::Box::new(low, high, dims(shape), BoxOptions::default())
        .expect("float space")
        .into()
}

fn floats(values: &[f32], shape: &[usize]) -> Value {
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    Value::Tensor(Tensor::new(&raw, shape, DType::Float32).expect("float tensor"))
}

fn discrete() -> Space {
    Discrete::new(2, DiscreteOptions::default())
        .expect("discrete")
        .into()
}

fn arm() -> (Space, Value) {
    (float_space(-1.0, 1.0, &[7]), floats(&[0.0; 7], &[7]))
}

fn image(height: usize, width: usize) -> Workload {
    let shape = [height, width, 3];
    let n = height * width * 3;
    Workload {
        name: format!("image_{width}x{height}"),
        lanes: 1,
        observation_space: image_space(&shape),
        action_space: discrete(),
        observation: Value::Tensor(Tensor::new(&bytes(n, 0), &shape, DType::Uint8).expect("image")),
        action: Value::Int(0),
        lane_action: Value::Int(0),
        payload: n,
    }
}

fn cameras(count: usize, height: usize, width: usize) -> Workload {
    let shape = [height, width, 3];
    let n = height * width * 3;
    let keys: Vec<String> = (0..count).map(|i| format!("camera_{i}")).collect();
    let space =
        Dict::new(keys.iter().map(|k| (k.as_str(), image_space(&shape)))).expect("cameras space");
    let mut observation = Metadata::new();
    for (i, key) in keys.iter().enumerate() {
        let frame = Tensor::new(&bytes(n, i as u64), &shape, DType::Uint8).expect("camera");
        observation.insert(key.as_str(), frame);
    }
    let (action_space, action) = arm();
    Workload {
        name: format!("cameras_{count}x{width}x{height}"),
        lanes: 1,
        observation_space: space.into(),
        action_space,
        observation: Value::Dict(observation),
        lane_action: action.clone(),
        action,
        payload: n * count,
    }
}

pub const IMAGE_SIZES: [(usize, usize); 8] = [
    (8, 8),
    (64, 64),
    (128, 128),
    (224, 224),
    (256, 256),
    (480, 640),
    (720, 1280),
    (1080, 1920),
];

const LANES: usize = 16;

pub fn all() -> Vec<Workload> {
    let mut out = vec![Workload {
        name: "small".into(),
        lanes: 1,
        observation_space: float_space(f64::NEG_INFINITY, f64::INFINITY, &[4]),
        action_space: discrete(),
        observation: floats(&[0.1, -0.2, 0.3, -0.4], &[4]),
        action: Value::Int(0),
        lane_action: Value::Int(0),
        payload: 16,
    }];
    out.extend(IMAGE_SIZES.iter().map(|&(h, w)| image(h, w)));
    out.push(cameras(2, 256, 256));
    out.push(cameras(4, 480, 512));
    let state: Vec<f32> = (0..LANES * 64).map(|i| i as f32 * 0.01).collect();
    let (action_space, lane_action) = arm();
    out.push(Workload {
        name: format!("vector_{LANES}x64"),
        lanes: LANES,
        observation_space: float_space(f64::NEG_INFINITY, f64::INFINITY, &[64]),
        action_space,
        observation: floats(&state, &[LANES, 64]),
        action: floats(&[0.0; LANES * 7], &[LANES, 7]),
        lane_action,
        payload: LANES * 64 * 4,
    });
    out
}

pub fn named(name: &str) -> Workload {
    all()
        .into_iter()
        .find(|w| w.name == name)
        .unwrap_or_else(|| panic!("no workload named {name}"))
}

/// Measures each of the server's steps `from..to`; step `to` returns them in its info.
struct Window {
    from: u64,
    to: u64,
    seen: u64,
    last: Spent,
    steps: Vec<Spent>,
}

impl Window {
    fn tick(&mut self) -> InfoDict {
        self.seen += 1;
        let mut info = InfoDict::new();
        if (self.from..=self.to).contains(&self.seen) {
            let now = Spent::now();
            if self.seen > self.from {
                self.steps.push(now.since(self.last));
            }
            self.last = now;
        }
        if self.seen == self.to {
            let typical = Spent::typical(&self.steps);
            info.insert("server_bytes", typical.bytes as i64);
            info.insert("server_blocks", typical.blocks as i64);
            info.insert("server_cpu_ns", typical.cpu_ns as i64);
        }
        info
    }
}

struct Single(Workload, Window);

impl Env for Single {
    fn observation_space(&self) -> Space {
        self.0.observation_space.clone()
    }
    fn action_space(&self) -> Space {
        self.0.action_space.clone()
    }
    fn reset(
        &mut self,
        _seed: Option<i64>,
        _options: Option<&InfoDict>,
    ) -> rlmesh::Result<(Value, InfoDict)> {
        Ok((self.0.observation.clone(), InfoDict::new()))
    }
    fn step(&mut self, _: Option<Value>) -> rlmesh::Result<(Value, f64, bool, bool, InfoDict)> {
        let info = self.1.tick();
        Ok((self.0.observation.clone(), 0.0, false, false, info))
    }
}

struct Lanes(Workload, Window);

impl VectorEnv for Lanes {
    fn num_envs(&self) -> u64 {
        self.0.lanes as u64
    }
    fn single_observation_space(&self) -> Space {
        self.0.observation_space.clone()
    }
    fn single_action_space(&self) -> Space {
        self.0.action_space.clone()
    }
    fn metadata(&self) -> Option<Metadata> {
        let mut metadata = Metadata::new();
        metadata.insert("autoreset_mode", "NextStep");
        Some(metadata)
    }
    fn reset(
        &mut self,
        _seed: Option<VectorSeed>,
        _options: Option<&InfoDict>,
    ) -> rlmesh::Result<(Value, InfoDict)> {
        Ok((self.0.observation.clone(), InfoDict::new()))
    }
    #[allow(clippy::type_complexity)]
    fn step(
        &mut self,
        _: Value,
    ) -> rlmesh::Result<(Value, Vec<f64>, Vec<bool>, Vec<bool>, InfoDict)> {
        let info = self.1.tick();
        let n = self.0.lanes;
        let done = vec![false; n];
        Ok((
            self.0.observation.clone(),
            vec![0.0; n],
            done.clone(),
            done,
            info,
        ))
    }
}

/// Serves `name` until stdin closes, measuring the `steps` steps a [`drive`] with the same
/// `warmup` times; `announce` gets the address once the env is reachable.
pub fn serve(name: &str, warmup: u64, steps: u64, announce: impl FnOnce(&str)) {
    let workload = named(name);
    let window = Window {
        from: warmup + 1,
        to: warmup + 1 + steps,
        seen: 0,
        last: Spent::default(),
        steps: Vec::with_capacity(steps as usize),
    };
    let options = EnvServerOptions {
        address: Some(":0/bench".into()),
        ..Default::default()
    };
    let server = if workload.lanes > 1 {
        EnvServer::vector(Lanes(workload, window), options)
    } else {
        EnvServer::new(Single(workload, window), options)
    }
    .expect("serve");
    server.start().expect("start");
    announce(server.address());
    let _ = std::io::stdin().read(&mut [0u8; 1]);
    server.shutdown().expect("shutdown");
}

pub struct Driven {
    pub payload: usize,
    pub times_ns: Vec<u64>,
    pub client: Spent,
    pub server: Spent,
}

/// Steps the env at `address` `warmup` times, then `steps` timed and counted steps, then one
/// more that carries the server's own count.
pub fn drive(name: &str, address: &str, warmup: u64, steps: u64) -> Driven {
    let workload = named(name);
    let options = RemoteEnvOptions::default().address(address);
    let action = workload.action.clone();
    let mut step: Box<dyn FnMut() -> InfoDict> = if workload.lanes > 1 {
        let mut env = RemoteVectorEnv::new(options).expect("connect");
        env.reset(None, None).expect("reset");
        Box::new(move || env.step(action.clone()).expect("step").4)
    } else {
        let mut env = RemoteEnv::new(options).expect("connect");
        env.reset(None, None).expect("reset");
        Box::new(move || env.step(action.clone()).expect("step").4)
    };
    for _ in 0..warmup {
        step();
    }
    let mut times_ns = Vec::with_capacity(steps as usize);
    let mut spent = Vec::with_capacity(steps as usize);
    for _ in 0..steps {
        let before = Spent::now();
        let started = Instant::now();
        step();
        times_ns.push(started.elapsed().as_nanos() as u64);
        spent.push(Spent::now().since(before));
    }
    let client = Spent::typical(&spent);
    let info = step();
    let server = |key: &str| match info.get(key) {
        Some(Value::Int(v)) => *v as u64,
        _ => panic!("the server did not report {key}"),
    };
    Driven {
        payload: workload.payload,
        times_ns,
        client,
        server: Spent {
            bytes: server("server_bytes"),
            blocks: server("server_blocks"),
            cpu_ns: server("server_cpu_ns"),
        },
    }
}
