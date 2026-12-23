#![allow(missing_docs)]

use std::sync::Arc;

use bytes::Bytes;

use crate::binding::spaces;
use crate::{Error, Result};

/// One row's episode identity: the runtime-minted id (UUIDv7, never repeats) and the
/// explicit seed the episode was reset with, if any.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EpisodeInfo {
    /// Minted by the runtime (UUIDv7); never repeats.
    pub episode_id: String,
    /// The explicit reset seed; `None` when the episode was not explicitly
    /// seeded (a genuine seed of 0 is `Some(0)`).
    pub seed: Option<i64>,
    /// The route (env) the row arrived on: a model's episode store tags its
    /// entries with it, so an env's teardown drops that env's entries.
    pub env_id: String,
}

/// The per-predict sampling seed: a reproducible mix of the episode's reset
/// seed and the re-plan ordinal within that episode.
///
/// Each forward is reproducible on its own, whatever other episodes ran
/// between. The SDK stamps the result on the predict context as
/// `predict_seed`. FNV-1a over the seed and the ordinal, masked to 32 bits so
/// every framework's seeding API accepts it.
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

/// Routing metadata attached to a [`ModelObservation`].
///
/// Row `i` of the batched observation belongs to `episodes[i]`; there is no
/// positional lane, so a model keys per-episode state by `episode_id`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelRouteContext {
    /// Identifier of the session this request belongs to (correlation only).
    pub session_id: String,
    /// The connected env container (UUIDv7) this adapter serves. The routing key.
    pub env_id: String,
    /// Identifier of this individual request.
    pub request_id: String,
    /// Ordered per-row episode identity (length `== num_envs`).
    pub episodes: Vec<EpisodeInfo>,
}

impl ModelRouteContext {
    /// The first row's episode id, or `""` if the batch is empty. The natural
    /// choice for single-env handlers.
    pub fn primary_episode_id(&self) -> &str {
        self.episodes
            .first()
            .map(|episode| episode.episode_id.as_str())
            .unwrap_or("")
    }

    /// The episode id of every row, in batch order.
    pub fn episode_ids(&self) -> Vec<String> {
        self.episodes
            .iter()
            .map(|episode| episode.episode_id.clone())
            .collect()
    }
}

/// An observation delivered to [`ModelHandler::predict`](crate::binding::model::ModelHandler::predict).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ModelObservation {
    /// Raw per-leaf observation wire bytes, if present.
    pub observation: Option<Vec<Bytes>>,
    /// Routing/episode metadata for this request.
    pub route: ModelRouteContext,
    /// Number of rows (sub-environments) in this batch (`== route.episodes.len()`).
    pub num_envs: usize,
    /// The env contract (spaces/metadata) for decoding the observation. Shared
    /// (`Arc`) so the per-predict hot path clones a refcount, not the contract.
    pub env_contract: Option<Arc<spaces::EnvContract>>,
    /// The env steps executed since the previous predict without one (replayed chunk
    /// frames), oldest first. Non-empty only on a route that negotiated history;
    /// the frame windows advance through them before this request's observation.
    pub history: Vec<HistoryFrame>,
    /// The producer's per-group env-step counter at `observation`; required
    /// once history is negotiated (a gap or repeat is a rejected request).
    pub step: Option<i64>,
    /// Rows whose last chunk the driver cut short, each with the step its next chunk starts
    /// executing at: the model drops the actions it recorded for the row's episode from there.
    pub starts: Vec<(u32, i64)>,
}

/// One replayed env step delivered as history: the batched observation and
/// the row-aligned episode identity AT THAT STEP, plus its step counter.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HistoryFrame {
    /// Raw per-leaf observation wire bytes (see [`ModelObservation::observation`]).
    pub observation: Option<Vec<Bytes>>,
    /// Row `i` of `observation` belongs to `episodes[i]`.
    pub episodes: Vec<EpisodeInfo>,
    /// The step counter this frame was observed at.
    pub step: i64,
}

impl ModelObservation {
    /// The first row's episode id (see [`ModelRouteContext::primary_episode_id`]).
    pub fn episode_id(&self) -> &str {
        self.route.primary_episode_id()
    }

    /// The episode id of every row (see [`ModelRouteContext::episode_ids`]).
    pub fn episode_ids(&self) -> Vec<String> {
        self.route.episode_ids()
    }

    /// Validate the request carries everything a decode needs (observation, env contract,
    /// observation space) WITHOUT paying the batch decode, so a malformed request
    /// fails fast even on a chunk-replay step that skips the decode.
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

    /// Decode the observation into one typed [`SpaceValue`](spaces::SpaceValue) per lane (length
    /// `== num_envs`), using the route's pinned observation space.
    ///
    /// Errors if the observation is absent; check `observation.is_some()` first for
    /// an optional observation.
    pub fn decoded_lanes(&self) -> Result<Vec<spaces::SpaceValue>> {
        let leaves = self.observation.as_ref().ok_or_else(|| {
            Error::model("observation absent; cannot decode lanes (check is_some() first)")
        })?;
        self.decode_rows(leaves, self.num_envs)
    }

    /// Decode one history frame into one typed value per row (length `==
    /// frame.episodes.len()`), with the same observation space as the request.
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

    /// Decode a single-env observation. Errors unless exactly one lane is present.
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
