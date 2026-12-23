use rlmesh::binding::model::{
    EpisodeInfo, ModelHandler as _, ModelObservation, ModelRouteContext, ResolveOptions,
};
use rlmesh::lockstep::ServedModel;
use rlmesh::lockstep::map::contract_to_json;
use rlmesh_session::wire::{ModelEpisode, ModelGroup, ModelRequest, ModelResolve};
use rlmesh_spaces::leaves::encode_leaf_slab;
use rlmesh_spaces::{DType, SpaceValue, Tensor};

use super::echo_contract;

pub fn value(v: f32) -> SpaceValue {
    let bytes = [v, -v].iter().flat_map(|x| x.to_le_bytes()).collect();
    SpaceValue::Box(Tensor::from_vec(bytes, vec![2], DType::Float32).unwrap())
}

fn encoded(values: &[f32]) -> Vec<bytes::Bytes> {
    let rows: Vec<SpaceValue> = values.iter().map(|v| value(*v)).collect();
    encode_leaf_slab(&rows, &echo_contract().observation_space.unwrap()).unwrap()
}

pub fn observation(route: &str) -> ModelObservation {
    ModelObservation {
        observation: Some(encoded(&[1.0])),
        route: ModelRouteContext {
            env_id: route.into(),
            episodes: vec![EpisodeInfo::default()],
            ..ModelRouteContext::default()
        },
        num_envs: 1,
        ..ModelObservation::default()
    }
}

pub fn group(route: &str, values: &[f32]) -> ModelGroup {
    ModelGroup {
        route: route.into(),
        episodes: (0..values.len())
            .map(|i| ModelEpisode {
                id: format!("{route}-{i}"),
                seed: Some(i as i64),
            })
            .collect(),
        observation: encoded(values),
        history: Vec::new(),
        step: Some(0),
        starts: Vec::new(),
    }
}

pub fn resolve(route: &str, replan_every: u32) -> ModelRequest {
    ModelRequest::Resolve(ModelResolve {
        route: route.into(),
        contract_json: contract_to_json(&echo_contract()).to_string(),
        replan_every,
        delivers_history: false,
        reads_advisories: false,
    })
}

pub async fn resolved(model: &ServedModel, route: &str) -> rlmesh::Result<()> {
    let options = ResolveOptions {
        execution_horizon: 1,
        ..Default::default()
    };
    model
        .route_setup()
        .unwrap()
        .resolve_adapter(route, &echo_contract(), options)
        .await
        .map(|_| ())
}

pub async fn joined(model: ServedModel, route: &str) -> ServedModel {
    resolved(&model, route).await.unwrap();
    model
}
