use std::time::Duration;

use super::*;
use crate::env::sync_wire::{Actor, SyncLane, SyncVector, env_contract_of, vector_contract_of};
use crate::env::wire::{WireEnvAdapter, WireLaneAdapter};
use crate::lockstep::map::GymEnvInfo;
use crate::lockstep::served::Served;
use crate::{InfoDict, Value};

/// An env side served on a runtime of its own, as an env served apart from its driver is.
struct Apart(tokio::runtime::Handle, Arc<GymEnv>);

struct Forward(tokio::sync::mpsc::UnboundedSender<LockstepTicks>);

impl TickOut for Forward {
    fn send(&mut self, ticks: LockstepTicks) -> Result<(), GymError> {
        self.0
            .send(ticks)
            .map_err(|_| GymError::Closed("nobody reads the play".into()))
    }
}

#[async_trait::async_trait]
impl LockstepHandler for Apart {
    async fn handle(&self, request: Request) -> Result<LockstepReply, GymError> {
        let gym = Arc::clone(&self.1);
        self.0
            .spawn(async move { gym.handle(request).await })
            .await
            .expect("the env side runs")
    }

    fn plays(&self) -> bool {
        true
    }

    async fn play(
        &self,
        play: LockstepPlay,
        out: &mut (dyn TickOut + '_),
        cancel: &CancellationToken,
    ) -> Result<LockstepTicks, GymError> {
        let gym = Arc::clone(&self.1);
        let (tx, mut ticks) = tokio::sync::mpsc::unbounded_channel();
        let cancel = cancel.clone();
        let played = self
            .0
            .spawn(async move { gym.play(play, &mut Forward(tx), &cancel).await });
        while let Some(batch) = ticks.recv().await {
            out.send(batch)?;
        }
        played.await.expect("the env side runs")
    }
}

/// Step 1 takes 300 ms and step 2 holds its thread for 200 ms, each within the 400 ms timeout,
/// with the env side on one worker and the driver's clock on runtime of its own: step 1's tick
/// must leave within its 10 ms hold while step 2 runs.
async fn on_one_worker(env: Arc<dyn Served>) {
    let side = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .unwrap();
    let info = GymEnvInfo {
        contract: env.contract(),
        workflow_edition: String::new(),
        capabilities: Vec::new(),
        driver_defaults: None,
    };
    let mut map = crate::lockstep::GymMap::new(info, crate::lockstep::session::GYM_HZ).unwrap();
    describe(&ParticipantId::new("apart").unwrap(), &mut map).unwrap();
    let handler = Apart(
        side.handle().clone(),
        Arc::new(GymEnv::new(env, map.clone())),
    );
    let hooks = Arc::new(Applied::default());
    let ran = drive(
        Arc::new(handler),
        map,
        Duration::from_millis(400),
        Arc::clone(&hooks) as _,
    )
    .await;
    side.shutdown_background();
    let transport = ran
        .expect("each tick within its own deadline")
        .expect("it played");
    assert_eq!(transport.kind, crate::clock::TransportKind::Plays);
    assert_eq!(hooks.0.load(Ordering::SeqCst), 8);
}

const HOLDS: [Duration; 2] = [Duration::from_millis(300), Duration::from_millis(200)];

/// A sync env whose first steps hold their thread for [`HOLDS`] without yielding.
#[derive(Default)]
struct Holding(usize);

impl Holding {
    fn hold(&mut self) {
        if let Some(&held) = HOLDS.get(self.0) {
            let (gate, waiting) = std::sync::mpsc::channel::<()>();
            let _ = waiting.recv_timeout(held);
            drop(gate);
        }
        self.0 += 1;
    }

    fn space(shape: &[i64]) -> crate::spaces::Space {
        crate::spaces::Box::new(-1e6, 1e6, shape, crate::spaces::BoxOptions::default())
            .unwrap()
            .into()
    }
}

impl crate::Env for Holding {
    fn observation_space(&self) -> crate::spaces::Space {
        Self::space(&[2])
    }

    fn action_space(&self) -> crate::spaces::Space {
        Self::space(&[2])
    }

    fn reset(
        &mut self,
        _seed: Option<i64>,
        _options: Option<&InfoDict>,
    ) -> crate::Result<(Value, InfoDict)> {
        Ok((Self::space(&[2]).sample()?, InfoDict::new()))
    }

    fn step(
        &mut self,
        _action: Option<Value>,
    ) -> crate::Result<(Value, f64, bool, bool, InfoDict)> {
        self.hold();
        Ok((
            Self::space(&[2]).sample()?,
            0.0,
            false,
            false,
            InfoDict::new(),
        ))
    }
}

impl crate::VectorEnv for Holding {
    fn num_envs(&self) -> u64 {
        1
    }

    fn single_observation_space(&self) -> crate::spaces::Space {
        Self::space(&[2])
    }

    fn single_action_space(&self) -> crate::spaces::Space {
        Self::space(&[2])
    }

    fn reset(
        &mut self,
        _seed: Option<crate::VectorSeed>,
        _options: Option<&InfoDict>,
    ) -> crate::Result<(Value, InfoDict)> {
        Ok((Self::space(&[1, 2]).sample()?, InfoDict::new()))
    }

    fn step(
        &mut self,
        _actions: Value,
    ) -> crate::Result<(Value, Vec<f64>, Vec<bool>, Vec<bool>, InfoDict)> {
        self.hold();
        Ok((
            Self::space(&[1, 2]).sample()?,
            vec![0.0],
            vec![false],
            vec![false],
            InfoDict::new(),
        ))
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_async_env_s_step_that_holds_the_env_side_s_one_worker_does_not_withhold_the_tick_before_it()
 {
    let mut env = Ticker::new(1, 100);
    env.off_runtime = false;
    env.holds_thread = vec![(1, HOLDS[0]), (2, HOLDS[1])];
    on_one_worker(Arc::new(env)).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_lane_env_s_step_that_holds_its_thread_does_not_withhold_the_tick_before_it() {
    let env = Holding::default();
    let contract = env_contract_of(&env).unwrap();
    let lane = SyncLane::new(Box::new(env), &contract).unwrap();
    on_one_worker(Arc::new(WireLaneAdapter::new(vec![lane]).unwrap())).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_vector_env_s_step_that_holds_its_thread_does_not_withhold_the_tick_before_it() {
    let env = Holding::default();
    let contract = vector_contract_of(&env).unwrap();
    let boxed: Box<dyn crate::VectorEnv + Send> = Box::new(env);
    let (actor, _thread) = Actor::spawn("holding".into(), boxed).unwrap();
    let vector = SyncVector::new(actor, &contract).unwrap();
    on_one_worker(Arc::new(WireEnvAdapter::new(vector).unwrap())).await;
}
