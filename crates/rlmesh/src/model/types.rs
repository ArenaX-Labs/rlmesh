#![allow(missing_docs)]

use std::sync::Arc;

use bytes::Bytes;

use crate::binding::spaces;
use crate::{Error, Result};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EpisodeInfo {
    /// UUIDv7: never repeats.
    pub episode_id: String,
    /// `None` when the episode was not seeded; a seed of 0 is `Some(0)`.
    pub seed: Option<i64>,
    /// An env's teardown drops the episode state tagged with it.
    pub env_id: String,
}

/// The sampling seed of one predict: FNV-1a over the episode's reset seed and the predict's ordinal
/// in it, so that each forward is reproducible whatever other episodes ran between. Masked to 32
/// bits, which every framework's seeding accepts.
pub fn predict_seed(episode_seed: i64, predict_index: u64) -> i64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

    fn update(mut hash: u64, bytes: &[u8]) -> u64 {
        for byte in bytes {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(FNV_PRIME);
        }
        hash
    }

    let mut hash = FNV_OFFSET;
    hash = update(hash, &episode_seed.to_le_bytes());
    hash = update(hash, &[0xfe]);
    hash = update(hash, &predict_index.to_le_bytes());
    (hash & u64::from(u32::MAX)) as i64
}

/// Row `i` belongs to `episodes[i]`: key per-episode state by its id, never by lane.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelRouteContext {
    /// For correlation only.
    pub session_id: String,
    /// The env container (UUIDv7), and the routing key.
    pub env_id: String,
    pub request_id: String,
    pub episodes: Vec<EpisodeInfo>,
}

impl ModelRouteContext {
    /// `""` for an empty batch.
    pub fn primary_episode_id(&self) -> &str {
        self.episodes
            .first()
            .map(|episode| episode.episode_id.as_str())
            .unwrap_or("")
    }

    pub fn episode_ids(&self) -> Vec<String> {
        self.episodes
            .iter()
            .map(|episode| episode.episode_id.clone())
            .collect()
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ModelObservation {
    /// The wire bytes, one entry per leaf.
    pub observation: Option<Vec<Bytes>>,
    pub route: ModelRouteContext,
    pub num_envs: usize,
    pub env_contract: Option<Arc<spaces::EnvContract>>,
    /// The env steps since the last predict, oldest first: only on a route that negotiated history.
    /// The frame windows take them before `observation`.
    pub history: Vec<HistoryFrame>,
    /// The env-step counter at `observation`: with history, a gap or a repeat is refused.
    pub step: Option<i64>,
    /// Rows whose last chunk was cut short, with the step the next one starts at: the model drops
    /// what it recorded from there.
    pub starts: Vec<(u32, i64)>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct HistoryFrame {
    pub observation: Option<Vec<Bytes>>,
    pub episodes: Vec<EpisodeInfo>,
    pub step: i64,
}

impl ModelObservation {
    pub fn episode_id(&self) -> &str {
        self.route.primary_episode_id()
    }

    pub fn episode_ids(&self) -> Vec<String> {
        self.route.episode_ids()
    }

    /// Without the batch decode, so that a malformed request fails on a replayed step too.
    pub fn ensure_decodable(&self) -> Result<()> {
        if self.observation.is_none() {
            return Err(Error::model(
                "observation absent; a predict request must carry an observation",
            ));
        }
        let contract = self
            .env_contract
            .as_ref()
            .ok_or_else(|| Error::model("observation missing env contract; cannot decode"))?;
        if contract.observation_space.is_none() {
            return Err(Error::model("env contract missing observation space"));
        }
        Ok(())
    }

    pub fn decoded_lanes(&self) -> Result<Vec<spaces::SpaceValue>> {
        let leaves = self.observation.as_ref().ok_or_else(|| {
            Error::model("observation absent; cannot decode lanes (check is_some() first)")
        })?;
        self.decode_rows(leaves, self.num_envs)
    }

    pub fn decoded_history_lanes(&self, frame: &HistoryFrame) -> Result<Vec<spaces::SpaceValue>> {
        let leaves = frame
            .observation
            .as_ref()
            .ok_or_else(|| Error::model("history frame carries no observation"))?;
        self.decode_rows(leaves, frame.episodes.len())
    }

    fn decode_rows(&self, leaves: &[Bytes], rows: usize) -> Result<Vec<spaces::SpaceValue>> {
        let contract = self
            .env_contract
            .as_ref()
            .ok_or_else(|| Error::model("observation missing env contract; cannot decode"))?;
        let space = contract
            .observation_space
            .as_ref()
            .ok_or_else(|| Error::model("env contract missing observation space"))?;
        rlmesh_spaces::leaves::decode_leaf_slab(leaves, space, rows)
            .map_err(|err| Error::model(err.to_string()))
    }

    /// Refuses more than one lane.
    pub fn decoded(&self) -> Result<spaces::SpaceValue> {
        let mut lanes = self.decoded_lanes()?;
        if lanes.len() != 1 {
            return Err(Error::model(format!(
                "decoded() requires a single-env observation, got {} lanes",
                lanes.len()
            )));
        }
        Ok(lanes.remove(0))
    }
}

pub(crate) fn check_actions_conform(
    action_space: &spaces::SpaceSpec,
    actions: &[spaces::SpaceValue],
) -> Result<()> {
    for (lane, action) in actions.iter().enumerate() {
        if let spaces::Conformance::Structural(err) = spaces::conform(action_space, action) {
            return Err(Error::model(format!(
                "model action for lane {lane} does not match the action space: {err}"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binding::spaces::{DType, SpaceValue, Tensor};

    fn obs_space() -> spaces::SpaceSpec {
        spaces::spaces::BoxSpaceBuilder::scalar(0.0, 255.0, vec![1])
            .dtype(DType::Uint8)
            .build()
            .unwrap()
    }

    fn box_u8(v: u8) -> SpaceValue {
        SpaceValue::Box(Tensor::from_vec(vec![v], vec![1], DType::Uint8).unwrap())
    }

    fn observation(values: &[SpaceValue]) -> ModelObservation {
        let space = obs_space();
        let wire = rlmesh_spaces::leaves::encode_leaf_slab(values, &space).unwrap();
        let contract = spaces::EnvContract {
            id: "T".into(),
            action_space: None,
            observation_space: Some(space),
            metadata: None,
            render_mode: String::new(),
            num_envs: values.len() as u32,
            autoreset_mode: Default::default(),
        };
        ModelObservation {
            history: Vec::new(),
            step: None,
            observation: Some(wire),
            route: ModelRouteContext::default(),
            num_envs: values.len(),
            env_contract: Some(Arc::new(contract)),
            starts: Vec::new(),
        }
    }

    #[test]
    fn predict_seed_law() {
        assert_eq!(predict_seed(7, 3), predict_seed(7, 3));
        assert_ne!(predict_seed(7, 0), predict_seed(7, 1));
        assert_ne!(predict_seed(7, 0), predict_seed(8, 0));
        for (seed, index) in [(0, 0), (-1, 0), (i64::MIN, u64::MAX), (i64::MAX, 1)] {
            let derived = predict_seed(seed, index);
            assert!((0..=i64::from(u32::MAX)).contains(&derived), "{derived}");
        }
    }

    #[test]
    fn decoded_lanes_roundtrips_each_lane() {
        let lanes = vec![box_u8(5), box_u8(9), box_u8(0)];
        assert_eq!(observation(&lanes).decoded_lanes().unwrap(), lanes);
    }

    #[test]
    fn malformed_requests_are_refused_by_ensure_decodable_and_decoded_lanes() {
        assert!(observation(&[box_u8(3)]).ensure_decodable().is_ok());
        let mut no_obs = observation(&[box_u8(3)]);
        no_obs.observation = None;
        assert!(no_obs.ensure_decodable().is_err(), "ensure_decodable");
        assert!(no_obs.decoded_lanes().is_err(), "decoded_lanes");
        let mut no_contract = observation(&[box_u8(3)]);
        no_contract.env_contract = None;
        assert!(no_contract.ensure_decodable().is_err());
    }

    #[test]
    fn decoded_requires_exactly_one_lane() {
        assert_eq!(observation(&[box_u8(7)]).decoded().unwrap(), box_u8(7));
        assert!(observation(&[box_u8(1), box_u8(2)]).decoded().is_err());
    }

    #[test]
    fn check_actions_conform_rejects_structural_mismatch() {
        let space = obs_space();

        assert!(check_actions_conform(&space, &[box_u8(0)]).is_ok());
        assert!(check_actions_conform(&space, &[box_u8(0), box_u8(1)]).is_ok());

        assert!(check_actions_conform(&space, &[SpaceValue::Discrete(0)]).is_err());
        let wide = SpaceValue::Box(Tensor::from_vec(vec![0u8, 1], vec![2], DType::Uint8).unwrap());
        assert!(check_actions_conform(&space, &[wide]).is_err());
    }
}
