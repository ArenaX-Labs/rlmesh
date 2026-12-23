use super::handler::ModelHandler;
use super::types::ModelObservation;
use super::worker::ModelWorker;
use super::*;
use crate::binding::model::{RunLocalOptions, run_model_local};
use crate::binding::spaces;
use crate::spaces::Space;
use crate::{Env, EnvServer, EnvServerOptions, ErrorClass, InfoDict, Kwargs, Result, Value};
use async_trait::async_trait;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

fn served_env() -> (EnvServer, String) {
    let server = EnvServer::new(
        crate::run::tests::Steps::new(),
        EnvServerOptions {
            address: Some(crate::tests::ENV_ADDRESS.into()),
            options: Some(crate::tests::env_serve_options()),
            ..Default::default()
        },
    )
    .unwrap();
    server.start().unwrap();
    let address = server.address().to_string();
    (server, address)
}

#[derive(Default)]
struct Log {
    indices: Vec<(String, u64, u64)>,
    ended: Vec<String>,
    closes: usize,
    batch_sizes: Vec<usize>,
}

struct Counting {
    log: Arc<Mutex<Log>>,
}

impl Policy for Counting {
    const CONTEXT: Corners = Corners::PREDICT;

    fn predict_with_context(
        &mut self,
        _observation: Value,
        context: &mut PredictContext<'_>,
    ) -> Result<Value> {
        let count = context.state.get_or_insert_with("count", || 0u64)?;
        *count += 1;
        let count = *count;
        self.log.lock().unwrap().indices.push((
            context.episode_id.to_string(),
            context.predict_index,
            count,
        ));
        Ok(Value::Int(0))
    }

    fn on_episode_end(&mut self, episode_id: &str) -> Result<()> {
        self.log.lock().unwrap().ended.push(episode_id.to_string());
        Ok(())
    }

    fn close(&mut self) -> Result<()> {
        self.log.lock().unwrap().closes += 1;
        Ok(())
    }
}

#[test]
fn a_context_policy_counts_per_episode_and_hears_each_episode_end() {
    let (server, address) = served_env();
    let log = Arc::new(Mutex::new(Log::default()));
    let model = Model::new(
        Counting {
            log: Arc::clone(&log),
        },
        ModelOptions::default(),
    )
    .unwrap();
    run_model_local(
        &model,
        RunLocalOptions::parse(&address).unwrap().for_episodes(2),
    )
    .unwrap();
    {
        let log = log.lock().unwrap();
        assert_eq!(log.indices.len(), 6, "three predicts per episode");
        for (index, (_, predict_index, count)) in log.indices.iter().enumerate() {
            assert_eq!(*predict_index as usize, index % 3);
            assert_eq!(
                *count as usize,
                index % 3 + 1,
                "state lives for the episode"
            );
        }
        assert_eq!(log.ended.len(), 2, "one episode end per episode");
        assert_eq!(log.closes, 0, "a run borrows the model");
    }
    model.close().unwrap();
    model.close().unwrap();
    assert_eq!(log.lock().unwrap().closes, 1, "close fires once");
    let error = run_model_local(&model, RunLocalOptions::parse(&address).unwrap()).unwrap_err();
    assert_eq!(error.class(), ErrorClass::RuntimeError, "{error}");
    drop(server);
}

struct BatchOnly {
    log: Arc<Mutex<Log>>,
}

impl Policy for BatchOnly {
    const CORNERS: Corners = Corners::PREDICT_BATCH;

    fn predict_batch(&mut self, observations: Vec<Value>) -> Result<Vec<Value>> {
        self.log
            .lock()
            .unwrap()
            .batch_sizes
            .push(observations.len());
        Ok(observations.iter().map(|_| Value::Int(1)).collect())
    }
}

#[test]
fn predict_derives_from_predict_batch_as_a_batch_of_one() {
    let (server, address) = served_env();
    let log = Arc::new(Mutex::new(Log::default()));
    let model = Model::new(
        BatchOnly {
            log: Arc::clone(&log),
        },
        ModelOptions::default(),
    )
    .unwrap();
    run_model_local(&model, RunLocalOptions::parse(&address).unwrap()).unwrap();
    assert_eq!(log.lock().unwrap().batch_sizes, vec![1, 1, 1]);
    drop(server);
}

#[test]
fn a_closure_is_a_policy_and_with_context_reads_the_context() {
    let (server, address) = served_env();
    let greedy = Model::new(|_obs: Value| Ok(Value::Int(0)), ModelOptions::default()).unwrap();
    run_model_local(&greedy, RunLocalOptions::parse(&address).unwrap()).unwrap();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&seen);
    let model = Model::new(
        with_context(move |_obs: Value, context: &mut PredictContext<'_>| {
            sink.lock().unwrap().push(context.predict_index);
            Ok(Value::Int(1))
        }),
        ModelOptions::default(),
    )
    .unwrap();
    run_model_local(&model, RunLocalOptions::parse(&address).unwrap()).unwrap();
    assert_eq!(*seen.lock().unwrap(), vec![0, 1, 2]);
    drop(server);
}

#[test]
fn options_hooks_replace_the_policy_hooks() {
    let (server, address) = served_env();
    let log = Arc::new(Mutex::new(Log::default()));
    let ended = Arc::new(AtomicUsize::new(0));
    let closed = Arc::new(AtomicUsize::new(0));
    let (ended_hook, closed_hook) = (Arc::clone(&ended), Arc::clone(&closed));
    let model = Model::new(
        Counting {
            log: Arc::clone(&log),
        },
        ModelOptions {
            on_episode_end: Some(Box::new(move |_id: &str| {
                ended_hook.fetch_add(1, Ordering::SeqCst);
                Ok(())
            })),
            on_close: Some(Box::new(move || {
                closed_hook.fetch_add(1, Ordering::SeqCst);
                Ok(())
            })),
            ..Default::default()
        },
    )
    .unwrap();
    run_model_local(&model, RunLocalOptions::parse(&address).unwrap()).unwrap();
    drop(model);
    let log = log.lock().unwrap();
    assert!(
        log.ended.is_empty() && log.closes == 0,
        "the policy's hooks are replaced"
    );
    assert_eq!(ended.load(Ordering::SeqCst), 1);
    assert_eq!(closed.load(Ordering::SeqCst), 1, "the last drop closes");
    drop(server);
}

struct NoCorner;
impl Policy for NoCorner {
    const CORNERS: Corners = Corners::NONE;
}

struct ContextNotListed;
impl Policy for ContextNotListed {
    const CONTEXT: Corners = Corners::PREDICT_BATCH;
}

struct StaticChunkNoCorner;
impl Policy for StaticChunkNoCorner {
    const NATIVE_CHUNK: Option<u32> = Some(4);
}

struct ZeroChunk;
impl Policy for ZeroChunk {
    const CORNERS: Corners = Corners::PREDICT.union(Corners::PREDICT_CHUNK);
    const NATIVE_CHUNK: Option<u32> = Some(0);
}

struct LoadedChunk {
    closes: Arc<AtomicUsize>,
}
impl Policy for LoadedChunk {
    fn native_chunk(&self) -> Option<u32> {
        Some(2)
    }
    fn close(&mut self) -> Result<()> {
        self.closes.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

#[test]
fn invalid_declarations_are_refused_at_construction() {
    let class = |result: Result<Model>| result.unwrap_err().class();
    assert_eq!(
        class(Model::new(NoCorner, ModelOptions::default())),
        ErrorClass::TypeError
    );
    assert_eq!(
        class(Model::new(ContextNotListed, ModelOptions::default())),
        ErrorClass::TypeError
    );
    assert_eq!(
        class(Model::new(StaticChunkNoCorner, ModelOptions::default())),
        ErrorClass::TypeError
    );
    assert_eq!(
        class(Model::new(ZeroChunk, ModelOptions::default())),
        ErrorClass::ValueError
    );
    let closes = Arc::new(AtomicUsize::new(0));
    assert_eq!(
        class(Model::new(
            LoadedChunk {
                closes: Arc::clone(&closes)
            },
            ModelOptions::default()
        )),
        ErrorClass::TypeError
    );
    assert_eq!(
        closes.load(Ordering::SeqCst),
        0,
        "a failed constructor runs no hook"
    );
}

struct ChunkOnly(Arc<Mutex<Vec<u32>>>);
impl Policy for ChunkOnly {
    const CORNERS: Corners = Corners::PREDICT_CHUNK;

    fn predict_chunk(&mut self, _observation: Value, execution_horizon: u32) -> Result<Value> {
        self.0.lock().unwrap().push(execution_horizon);
        Ok(Value::List(vec![Value::Int(0), Value::Int(1)]))
    }
}

#[test]
fn a_model_with_only_a_chunk_corner_steps_with_each_chunks_first_action() {
    let horizons = Arc::new(Mutex::new(Vec::new()));
    let model = Model::new(ChunkOnly(Arc::clone(&horizons)), ModelOptions::default()).unwrap();
    let mut env = crate::run::tests::Steps::new();
    let result = model.run(&mut env, crate::RunOptions::default()).unwrap();
    let steps = result.total_steps() as usize;
    assert!(steps > 0);
    assert_eq!(*horizons.lock().unwrap(), vec![1; steps]);
}

#[derive(Default)]
struct Keyed {
    checkpoint: Option<String>,
}

impl Policy for Keyed {
    const LOAD_KEYS: Option<&'static [LoadKey]> =
        Some(&[LoadKey::required("checkpoint"), LoadKey::optional("device")]);

    fn load(&mut self, config: &Kwargs) -> Result<()> {
        self.checkpoint = Some(config.get("checkpoint").unwrap().as_text()?.to_string());
        Ok(())
    }

    fn predict(&mut self, _observation: Value) -> Result<Value> {
        Ok(Value::Int(0))
    }
}

#[derive(Default)]
struct NoLoad;
impl Policy for NoLoad {}

fn config(pairs: &[(&str, &str)]) -> Kwargs {
    pairs
        .iter()
        .map(|(key, value)| (key.to_string(), Value::Text(value.to_string())))
        .collect()
}

#[test]
fn load_keys_are_checked_in_pythons_order() {
    let model = Model::from_config::<Keyed>(config(&[("checkpoint", "a.pt")])).unwrap();
    drop(model);
    let error = Model::from_config::<Keyed>(config(&[("zeta", "1"), ("alpha", "2")])).unwrap_err();
    assert_eq!(error.class(), ErrorClass::ValueError);
    assert_eq!(
        error.to_string(),
        "missing required parameter: 'checkpoint'"
    );
    let error = Model::from_config::<Keyed>(config(&[
        ("checkpoint", "a.pt"),
        ("zeta", "1"),
        ("alpha", "2"),
    ]))
    .unwrap_err();
    assert_eq!(error.class(), ErrorClass::ValueError);
    assert_eq!(
        error.to_string(),
        "extra='passthrough' but load has no **kwargs to forward: alpha, zeta"
    );
    let error = Model::new(Keyed::default(), ModelOptions::default()).unwrap_err();
    assert_eq!(error.class(), ErrorClass::TypeError);
    assert!(error.to_string().contains("'checkpoint'"), "{error}");
}

#[test]
fn the_default_load_accepts_only_an_empty_config() {
    Model::from_config::<NoLoad>(Kwargs::new()).unwrap();
    let error = Model::from_config::<NoLoad>(config(&[("b", "1"), ("a", "2")])).unwrap_err();
    assert_eq!(error.class(), ErrorClass::TypeError);
    assert_eq!(
        error.to_string(),
        "model received construction params (a, b) but does not override load(...) to apply \
         them; implement load(**kwargs) to consume the binding"
    );
}

#[test]
fn an_unwritten_listed_corner_fails_with_the_runtime_error_class() {
    let (server, address) = served_env();
    let model = Model::new(NoLoad, ModelOptions::default()).unwrap();
    let error = run_model_local(&model, RunLocalOptions::parse(&address).unwrap()).unwrap_err();
    assert_eq!(error.class(), ErrorClass::RuntimeError, "{error}");
    assert!(error.to_string().contains("Corners::PREDICT"), "{error}");
    drop(server);
}

#[test]
fn a_corner_that_re_enters_its_own_model_fails_instead_of_deadlocking() {
    let (server, address) = served_env();
    let slot: Arc<Mutex<Option<Model>>> = Arc::new(Mutex::new(None));
    let seen = Arc::new(Mutex::new(None));
    let (inner, sink) = (Arc::clone(&slot), Arc::clone(&seen));
    let model = Model::new(
        move |_obs: Value| {
            let model = inner.lock().unwrap().clone();
            if let Some(model) = model {
                *sink.lock().unwrap() = Some(model.close().unwrap_err().class());
                drop(model);
            }
            Ok(Value::Int(0))
        },
        ModelOptions::default(),
    )
    .unwrap();
    *slot.lock().unwrap() = Some(model.clone());
    run_model_local(&model, RunLocalOptions::parse(&address).unwrap()).unwrap();
    assert_eq!(*seen.lock().unwrap(), Some(ErrorClass::RuntimeError));
    slot.lock().unwrap().take();
    drop(server);
}

const GRIPPER_TAGS: &str = r#"{
    "observation": {"state": {"type": "state", "role": "proprio/gripper"}},
    "action": {"components": [{"role": "action/gripper", "dim": 1, "range": [0.0, 10.0]}]}
}"#;
const GRIPPER_SPEC: &str = r#"{
    "input": {"state": {"type": "state", "container": "list", "dtype": "float32",
                        "components": [{"role": "proprio/gripper", "dim": 1}]}},
    "output": {"components": [{"role": "action/gripper", "dim": 1, "range": [0.0, 10.0]}]}
}"#;

struct Gripper {
    step: i64,
}

impl Env for Gripper {
    fn observation_space(&self) -> Space {
        let state =
            crate::spaces::Box::new(0.0, 10.0, [1], crate::spaces::BoxOptions::default()).unwrap();
        crate::spaces::Dict::new([("state", state)]).unwrap().into()
    }
    fn action_space(&self) -> Space {
        crate::spaces::Box::new(0.0, 10.0, [1], crate::spaces::BoxOptions::default())
            .unwrap()
            .into()
    }
    fn reset(
        &mut self,
        _seed: Option<i64>,
        _options: Option<&InfoDict>,
    ) -> Result<(Value, InfoDict)> {
        self.step = 0;
        Ok((self.observation_space().sample()?, InfoDict::new()))
    }
    fn step(&mut self, _action: Option<Value>) -> Result<(Value, f64, bool, bool, InfoDict)> {
        self.step += 1;
        let observation = self.observation_space().sample()?;
        Ok((observation, 1.0, self.step >= 4, false, InfoDict::new()))
    }
}

fn served_gripper() -> (EnvServer, String) {
    let server = EnvServer::new(
        Gripper { step: 0 },
        EnvServerOptions {
            address: Some(crate::tests::ENV_ADDRESS.into()),
            tags: Some(crate::ext::env_tags_from_json(GRIPPER_TAGS).unwrap()),
            options: Some(crate::tests::env_serve_options()),
            ..Default::default()
        },
    )
    .unwrap();
    server.start().unwrap();
    let address = server.address().to_string();
    (server, address)
}

struct Planner {
    chunks: Arc<AtomicUsize>,
}

impl Policy for Planner {
    const CORNERS: Corners = Corners::PREDICT.union(Corners::PREDICT_CHUNK);
    const NATIVE_CHUNK: Option<u32> = Some(2);

    fn spec() -> Option<SpecArg> {
        Some(
            crate::ext::model_spec_from_json(GRIPPER_SPEC)
                .unwrap()
                .into(),
        )
    }

    fn predict(&mut self, _observation: Value) -> Result<Value> {
        Ok(Value::List(vec![Value::Float(1.0)]))
    }

    fn predict_chunk(&mut self, observation: Value, execution_horizon: u32) -> Result<Value> {
        assert_eq!(execution_horizon, 2);
        assert!(
            observation.as_dict().is_ok(),
            "the adapted input: {observation:?}"
        );
        self.chunks.fetch_add(1, Ordering::SeqCst);
        let frame = Value::List(vec![Value::Float(2.0)]);
        Ok(Value::List(vec![frame.clone(), frame]))
    }
}

#[test]
fn a_spec_model_resolves_its_adapter_and_replays_its_chunks() {
    let (server, address) = served_gripper();
    let chunks = Arc::new(AtomicUsize::new(0));
    let model = Model::new(
        Planner {
            chunks: Arc::clone(&chunks),
        },
        ModelOptions::default(),
    )
    .unwrap();
    assert!(matches!(model.spec(), Some(SpecArg::ModelSpec(_))));
    assert_eq!(model.native_chunk(), Some(2));
    let mut options = RunLocalOptions::parse(&address).unwrap();
    options = options.clock(crate::Clock::stepped().replan_every(2));
    run_model_local(&model, options).unwrap();
    assert_eq!(chunks.load(Ordering::SeqCst), 2);

    let plain = Model::new(
        |_obs: Value| Ok(Value::List(vec![Value::Float(0.0)])),
        ModelOptions::default(),
    )
    .unwrap();
    let error = run_model_local(&plain, RunLocalOptions::parse(&address).unwrap()).unwrap_err();
    assert!(
        error.class().is_subclass_of(ErrorClass::ValueError),
        "{error}"
    );
    assert!(error.to_string().contains("spec=None"), "{error}");
    let raw = Model::new(
        |obs: Value| {
            assert!(obs.as_dict().is_ok());
            Ok(Value::List(vec![Value::Float(0.0)]))
        },
        ModelOptions {
            spec: Some(NO_ADAPTER),
            ..Default::default()
        },
    )
    .unwrap();
    run_model_local(&raw, RunLocalOptions::parse(&address).unwrap()).unwrap();
    drop(server);
}

struct Liar;

impl Policy for Liar {
    const CORNERS: Corners = Corners::PREDICT.union(Corners::PREDICT_CHUNK);
    const NATIVE_CHUNK: Option<u32> = Some(2);

    fn spec() -> Option<SpecArg> {
        Some(
            crate::ext::model_spec_from_json(GRIPPER_SPEC)
                .unwrap()
                .into(),
        )
    }

    fn predict(&mut self, _observation: Value) -> Result<Value> {
        Ok(Value::List(vec![Value::Float(1.0)]))
    }

    fn predict_chunk(&mut self, _observation: Value, _execution_horizon: u32) -> Result<Value> {
        let frame = Value::List(vec![Value::Float(2.0)]);
        Ok(Value::List(vec![frame.clone(), frame.clone(), frame]))
    }
}

#[test]
fn a_chunk_of_the_wrong_length_is_a_value_error() {
    let (server, address) = served_gripper();
    let model = Model::new(Liar, ModelOptions::default()).unwrap();
    let error = run_model_local(
        &model,
        RunLocalOptions::parse(&address)
            .unwrap()
            .clock(crate::Clock::stepped().replan_every(2)),
    )
    .unwrap_err();
    assert!(error.to_string().contains("native_chunk=2"), "{error}");
    drop(server);
}

fn model_address() -> String {
    let base =
        rlmesh_session::transport::free_local_base(std::net::Ipv4Addr::LOCALHOST.into()).unwrap();
    format!("{base}/policy")
}

type ReadyWaiters = Mutex<Vec<(Option<u16>, std::sync::mpsc::Sender<()>)>>;

fn model_ready_at(address: &str) -> std::sync::mpsc::Receiver<()> {
    static WAITERS: std::sync::OnceLock<Arc<ReadyWaiters>> = std::sync::OnceLock::new();
    let waiters = WAITERS.get_or_init(|| {
        let waiters = Arc::new(ReadyWaiters::default());
        let notify = Arc::clone(&waiters);
        crate::binding::set_ready_hook(Some(Arc::new(move |ready: &crate::binding::Ready| {
            for (port, ready_tx) in notify.lock().unwrap().iter() {
                if ready.kind == "model" && *port == ready.port {
                    let _ = ready_tx.send(());
                }
            }
        })));
        waiters
    });
    let port = address
        .split(['#', '/'])
        .next()
        .and_then(|host| host.rsplit_once(':'))
        .and_then(|(_, port)| port.parse().ok());
    let (ready_tx, ready) = std::sync::mpsc::channel();
    waiters.lock().unwrap().push((port, ready_tx));
    ready
}

fn quick_serve(cancel: Option<crate::ext::CancelToken>) -> ModelServeOptions {
    ModelServeOptions {
        cancel,
        ..Default::default()
    }
}

#[test]
fn a_cancelled_serve_closes_the_model_and_fails_with_the_cancellation_class() {
    let log = Arc::new(Mutex::new(Log::default()));
    let model = Model::new(
        Counting {
            log: Arc::clone(&log),
        },
        ModelOptions::default(),
    )
    .unwrap();
    let cancel = crate::ext::CancelToken::new();
    cancel.cancel();
    let address = model_address();
    let error = model
        .serve(&address, quick_serve(Some(cancel.clone())))
        .unwrap_err();
    assert_eq!(error, crate::Error::Cancelled);
    assert_eq!(log.lock().unwrap().closes, 0);

    let serving = model.clone();
    let token = cancel.clone();
    let ready = model_ready_at(&address);
    let thread = std::thread::spawn(move || serving.serve(&address, quick_serve(Some(token))));
    ready
        .recv_timeout(Duration::from_secs(30))
        .expect("the serve announces it is ready");
    cancel.cancel();
    let result = thread.join().unwrap();
    assert_eq!(result.unwrap_err(), crate::Error::Cancelled);
    assert_eq!(log.lock().unwrap().closes, 1, "the serve-stop close ran");
    let error = model
        .serve(&model_address(), quick_serve(None))
        .unwrap_err();
    assert_eq!(error.class(), ErrorClass::RuntimeError);
}

fn serving(model: Model) -> (crate::RemoteModel, impl FnOnce()) {
    let address = model_address();
    let ready = model_ready_at(&address);
    let cancel = crate::ext::CancelToken::new();
    let thread = {
        let (address, cancel) = (address.clone(), cancel.clone());
        std::thread::spawn(move || model.serve(&address, quick_serve(Some(cancel))))
    };
    ready
        .recv_timeout(Duration::from_secs(30))
        .expect("the serve announces it is ready");
    let remote =
        crate::RemoteModel::new(crate::RemoteModelOptions::default().address(&address)).unwrap();
    let stop = move || {
        cancel.cancel();
        assert_eq!(thread.join().unwrap(), Err(crate::Error::Cancelled));
    };
    (remote, stop)
}

#[test]
fn a_served_models_authored_error_text_reaches_its_driver() {
    let model = Model::new(
        |_: Value| {
            Err(crate::binding::AttachedError::with_message(
                crate::Error::Timeout(Duration::from_secs(5), None),
                "authored timeout: checkpoint shard violet".into(),
            ))
        },
        ModelOptions::default(),
    )
    .unwrap();
    let (remote, stop) = serving(model);
    let error = crate::run(
        &remote,
        &mut crate::run::tests::Steps::new(),
        crate::RunOptions::default(),
    )
    .unwrap_err();
    stop();
    assert_eq!(error.class(), ErrorClass::ModelException);
    assert_eq!(
        error.to_string(),
        "[INTERNAL] authored timeout: checkpoint shard violet"
    );
}

#[test]
fn a_policy_drives_a_served_model_through_the_sync_facade() {
    let (remote, stop) =
        serving(Model::new(|_: Value| Ok(Value::Int(1)), ModelOptions::default()).unwrap());
    let (server, _) = served_env();
    let callback = Model::new(
        move |_: Value| {
            let mut binding = crate::bind(&remote, &server, crate::BindOptions::default())?;
            binding.reset(Some(0), None)?;
            let (observation, ..) = binding.step(None)?;
            binding.close()?;
            Ok(Value::Int(observation.as_int()? - 1))
        },
        ModelOptions::default(),
    )
    .unwrap();
    let result = callback.run(
        &mut crate::run::tests::Steps::new(),
        crate::RunOptions::default(),
    );
    callback.close().unwrap();
    stop();
    assert_eq!(result.unwrap().num_episodes(), 1);
}

#[test]
fn close_stops_a_running_serve_which_then_returns_ok() {
    let log = Arc::new(Mutex::new(Log::default()));
    let model = Model::new(
        Counting {
            log: Arc::clone(&log),
        },
        ModelOptions::default(),
    )
    .unwrap();
    let serving = model.clone();
    let address = model_address();
    let ready = model_ready_at(&address);
    let thread = std::thread::spawn(move || serving.serve(&address, quick_serve(None)));
    ready
        .recv_timeout(Duration::from_secs(30))
        .expect("the serve announces it is ready");
    model.close().unwrap();
    thread.join().unwrap().unwrap();
    assert_eq!(log.lock().unwrap().closes, 1);
}

#[test]
fn serve_refuses_a_v1_address() {
    let model = Model::new(|_obs: Value| Ok(Value::Int(0)), ModelOptions::default()).unwrap();
    let error = model
        .serve("tcp://127.0.0.1:0", ModelServeOptions::default())
        .unwrap_err();
    assert_eq!(error.class(), ErrorClass::ValueError);
    assert!(error.to_string().contains("host:port/policy"), "{error}");
}

#[tokio::test(flavor = "multi_thread")]
async fn sync_calls_from_async_code_name_their_twin() {
    tokio::spawn(async {
        let model = Model::new(|_obs: Value| Ok(Value::Int(0)), ModelOptions::default()).unwrap();
        let error = model
            .serve(":0/policy", ModelServeOptions::default())
            .unwrap_err();
        assert!(error.to_string().contains("serve_async"), "{error}");
        let error = model.close().unwrap_err();
        assert!(error.to_string().contains("close_async"), "{error}");
        model.close_async().await.unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn dropping_a_polled_serve_async_future_closes_the_model() {
    let closed = Arc::new(AtomicUsize::new(0));
    let hook = Arc::clone(&closed);
    let model = Model::new(
        |_obs: Value| Ok(Value::Int(0)),
        ModelOptions {
            on_close: Some(Box::new(move || {
                hook.fetch_add(1, Ordering::SeqCst);
                Ok(())
            })),
            ..Default::default()
        },
    )
    .unwrap();
    let address = model_address();
    let serve = model.serve_async(&address, quick_serve(None));
    let _ = tokio::time::timeout(Duration::from_millis(300), serve).await;
    model.close_async().await.unwrap();
    assert_eq!(closed.load(Ordering::SeqCst), 1);
}

#[test]
fn panicking_close_completes_the_lifecycle() {
    let model = Model::new(
        |_: Value| Ok(Value::Int(0)),
        ModelOptions {
            on_close: Some(Box::new(|| panic!("close boom"))),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        model
            .close()
            .unwrap_err()
            .to_string()
            .contains("close boom")
    );
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(model.close());
    });
    rx.recv_timeout(Duration::from_secs(1))
        .expect("second close must finish")
        .unwrap();
}

#[test]
fn serving_from_a_callers_runtime_root_does_not_nest_runtimes() {
    let model = Model::new(|_: Value| Ok(Value::Int(0)), ModelOptions::default()).unwrap();
    let cancel = crate::ext::CancelToken::new();
    let token = cancel.clone();
    let stop = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(100));
        token.cancel();
    });
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let address = model_address();
    let out = runtime.block_on(async { model.serve(&address, quick_serve(Some(cancel))) });
    stop.join().unwrap();
    assert_eq!(out.unwrap_err(), crate::Error::Cancelled);
}

#[test]
fn a_cancel_during_bind_stops_the_serve_while_another_call_shares_its_token() {
    let model = Model::new(|_: Value| Ok(Value::Int(0)), ModelOptions::default()).unwrap();
    let cancel = crate::ext::CancelToken::new();
    let _other_call = cancel.subscribe();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let address = model_address();
    let out = runtime.block_on(async {
        let mut serving = Box::pin(model.serve_async(&address, quick_serve(Some(cancel.clone()))));
        assert!(futures::poll!(serving.as_mut()).is_pending());
        cancel.cancel();
        tokio::time::timeout(Duration::from_secs(10), serving).await
    });
    let out = out.expect("the serve never heard the cancel");
    assert_eq!(out.unwrap_err(), crate::Error::Cancelled);
}

#[test]
fn a_start_that_fails_after_a_cancel_reports_the_cancel() {
    let model = Model::new(|_: Value| Ok(Value::Int(0)), ModelOptions::default()).unwrap();
    for (cancelled, expected) in [
        (true, ErrorClass::KeyboardInterrupt),
        (false, ErrorClass::ValueError),
    ] {
        let cancel = crate::ext::CancelToken::new();
        let cancels = vec![cancel.subscribe()];
        if cancelled {
            cancel.cancel();
        }
        let address = "tcp://127.0.0.1:5555";
        let served = super::facade::serve_blocking(
            model.shared(),
            address,
            quick_serve(None),
            false,
            cancels,
        );
        assert_eq!(served.unwrap_err().class(), expected);
    }
}

#[test]
fn a_cancel_has_told_the_server_to_stop_once_it_returns() {
    let token = crate::ext::CancelToken::new();
    let trigger = crate::lifecycle::ShutdownTrigger::new();
    let watcher = super::facade::CancelWatcher::start(vec![token.subscribe()], trigger.clone());
    assert_eq!(trigger.reason(), None);
    token.clone().cancel();
    assert_eq!(trigger.reason().as_deref(), Some("cancelled"));
    assert!(watcher.stop());
}

#[test]
fn dropping_a_cancel_watcher_stops_consuming_the_token() {
    let token = crate::ext::CancelToken::new();
    let trigger = crate::lifecycle::ShutdownTrigger::new();
    let watcher = super::facade::CancelWatcher::start(vec![token.subscribe()], trigger.clone());
    drop(watcher);
    token.cancel();
    assert_eq!(trigger.reason(), None);
    assert!(
        token.take(),
        "a dropped watcher must not consume an idle cancel"
    );
}

#[test]
fn final_model_drop_is_bounded_even_when_close_is_unresponsive() {
    let (release, blocked) = std::sync::mpsc::channel();
    let model = Model::new(
        |_: Value| Ok(Value::Int(0)),
        ModelOptions {
            on_close: Some(Box::new(move || {
                blocked.recv().unwrap();
                Ok(())
            })),
            ..Default::default()
        },
    )
    .unwrap()
    .with_drop_grace(Duration::from_millis(20));
    let (done, finished) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        drop(model);
        let _ = done.send(());
    });
    let out = finished.recv_timeout(Duration::from_secs(30));
    release.send(()).unwrap();
    out.expect("Drop must give up after its bound");
}

type SeenSpaces = Arc<Mutex<Vec<(Option<String>, Option<String>)>>>;

struct Adapterless {
    spaces: SeenSpaces,
}

impl Policy for Adapterless {
    const CONTEXT: Corners = Corners::PREDICT;

    fn spec() -> Option<SpecArg> {
        Some(SpecArg::NoAdapter)
    }

    fn predict_with_context(
        &mut self,
        _observation: Value,
        context: &mut PredictContext<'_>,
    ) -> Result<Value> {
        self.spaces.lock().unwrap().push((
            context.observation_space.map(ToString::to_string),
            context.action_space.map(ToString::to_string),
        ));
        Ok(context
            .action_space
            .map_or(Value::Int(0), |space| space.to_space().sample().unwrap()))
    }
}

#[test]
fn an_adapterless_policy_reads_its_envs_spaces_from_the_context() {
    let (server, address) = served_env();
    let spaces = SeenSpaces::default();
    let model = Model::new(
        Adapterless {
            spaces: Arc::clone(&spaces),
        },
        ModelOptions::default(),
    )
    .unwrap();
    run_model_local(&model, RunLocalOptions::parse(&address).unwrap()).unwrap();
    let spaces = spaces.lock().unwrap();
    assert_eq!(spaces.len(), 3);
    for (observation, action) in spaces.iter() {
        assert_eq!(observation.as_deref(), Some("Discrete(5)"));
        assert_eq!(action.as_deref(), Some("Discrete(2)"));
    }
    drop(server);
}

struct SmokeModel {
    predicts: Arc<AtomicUsize>,
    closes: Arc<AtomicUsize>,
}

#[async_trait]
impl ModelHandler for SmokeModel {
    async fn predict(&mut self, observation: ModelObservation) -> Result<Vec<spaces::SpaceValue>> {
        self.predicts.fetch_add(1, Ordering::SeqCst);
        Ok((0..observation.num_envs)
            .map(|_| {
                spaces::SpaceValue::Box(
                    spaces::Tensor::from_vec(vec![0u8], vec![1], spaces::DType::Uint8).unwrap(),
                )
            })
            .collect())
    }

    async fn on_close(&mut self) -> Result<()> {
        self.closes.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

#[test]
fn episode_budget_resolves_like_python() {
    let base = RunLocalOptions::parse(":0/env").unwrap();
    assert_eq!(base.episode_budget().unwrap(), 1);
    let seeded = base.clone().episode_seeds(vec![3, 4, 5]);
    assert_eq!(seeded.episode_budget().unwrap(), 3);
    assert_eq!(base.clone().for_episodes(7).episode_budget().unwrap(), 7);
    assert_eq!(base.clone().for_episodes(0).episode_budget().unwrap(), 0);
    assert_eq!(seeded.clone().for_episodes(3).episode_budget().unwrap(), 3);
    let error = seeded.for_episodes(2).episode_budget().unwrap_err();
    assert!(
        error
            .to_string()
            .contains("does not match len(episode_seeds)=3"),
        "{error}"
    );
}

#[tokio::test]
async fn run_local_zero_episodes_runs_nothing() {
    let unreachable = ":1/env";
    let predicts = Arc::new(AtomicUsize::new(0));
    let report = ModelWorker::new(SmokeModel {
        predicts: Arc::clone(&predicts),
        closes: Arc::new(AtomicUsize::new(0)),
    })
    .run_local_async(RunLocalOptions::parse(unreachable).unwrap().for_episodes(0))
    .await
    .unwrap();
    assert_eq!(report.total_episodes, 0);
    assert!(report.episodes.is_empty());
    assert_eq!(predicts.load(Ordering::SeqCst), 0);

    let error = ModelWorker::new(SmokeModel {
        predicts: Arc::clone(&predicts),
        closes: Arc::new(AtomicUsize::new(0)),
    })
    .run_local_async(
        RunLocalOptions::parse(unreachable)
            .unwrap()
            .for_episodes(2)
            .episode_seeds(vec![1]),
    )
    .await
    .unwrap_err();
    assert!(error.to_string().contains("does not match"), "{error}");
}

#[test]
fn run_local_options_cover_all_axes() {
    let run = RunLocalOptions::parse(":0/env")
        .unwrap()
        .for_episodes(5)
        .base_seed(123)
        .clock(crate::Clock::stepped().replan_every(8).latency(2));
    assert_eq!(run.max_episodes, Some(5));
    assert_eq!(run.base_seed, Some(123));
    assert_eq!(
        run.clock,
        crate::Clock::stepped().replan_every(8).latency(2).into()
    );
    assert_eq!(
        run.env_address,
        crate::ext::ConnectAddress::parse(":0/env").unwrap()
    );

    let default_run = RunLocalOptions::new(crate::ext::ConnectAddress::parse(":0/env").unwrap());
    assert_eq!(default_run.max_episodes, None);
    assert_eq!(default_run.base_seed, None);
    assert_eq!(default_run.clock, crate::Clock::default());
}

#[test]
fn run_local_warns_for_a_time_and_reports_the_cadence_an_unchunked_model_ran() {
    let _lock = crate::warnings::tests::HANDLER_LOCK.lock().unwrap();
    let (server, address) = served_env();
    let model = Model::new(
        |_observation: Value| Ok(Value::Int(1)),
        ModelOptions::default(),
    )
    .unwrap();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&seen);
    crate::set_warning_handler(Some(Box::new(move |warning| {
        sink.lock().unwrap().push(warning.message.clone());
        Ok(())
    })));
    let mut options = RunLocalOptions::parse(&address).unwrap();
    options.clock = crate::Clock::stepped()
        .replan_every(Duration::from_millis(200))
        .tick_hz(10.0)
        .into();
    let report = run_model_local(&model, options);
    crate::set_warning_handler(None);
    let clock = report.unwrap().clock.expect("a run reports its clock");
    assert_eq!(
        *seen.lock().unwrap(),
        [
            "replan_every=2 was requested but the model defines no predict_chunk(); running \
          un-chunked."
        ]
    );
    assert_eq!(clock.replan_every, 1);
    assert!(
        clock
            .note
            .as_deref()
            .is_some_and(|note| note.contains("replan_every=2 ran as 1")),
        "{clock:?}"
    );
    model.close().unwrap();
    drop(server);
}
