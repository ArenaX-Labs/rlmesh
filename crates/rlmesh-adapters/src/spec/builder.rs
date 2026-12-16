//! Builders for the two keyed trees: [`ModelSpecBuilder`] and [`EnvTagsBuilder`].

use std::collections::BTreeMap;

use super::action::Action;
use super::env_tags::{EnvTags, ObsNode};
use super::model::{InputNode, ModelSpec, Timing};

/// A [`ModelSpec`] whose input is a dict, built one keyed input at a time.
///
/// A repeated key replaces the earlier input. A builder given no `output` builds an action
/// of no components. Nothing is checked until the spec is parsed or resolved.
#[derive(Debug, Clone, Default, PartialEq)]
#[must_use = "a model spec builder does nothing until it is built"]
pub struct ModelSpecBuilder {
    input: BTreeMap<String, InputNode>,
    output: Option<Action>,
    allow: Vec<String>,
    timing: Timing,
}

impl ModelSpec {
    /// A spec whose input is a dict, built key by key; see [`ModelSpecBuilder`].
    ///
    /// ```
    /// use rlmesh_adapters::roles::core::{IMAGE_PRIMARY, INSTRUCTION};
    /// use rlmesh_adapters::roles::manipulation::{
    ///     ACTION_DELTA_POS, ACTION_DELTA_ROT, ACTION_GRIPPER, EEF_POS, EEF_ROT, GRIPPER_POS,
    /// };
    /// use rlmesh_adapters::v1::*;
    /// use RotationEncoding::Rot6d;
    ///
    /// let spec = ModelSpec::builder()
    ///     .input("image", Image::new(IMAGE_PRIMARY).size(224))
    ///     .input("proprio", State::new([
    ///         role(EEF_POS),
    ///         role(EEF_ROT).encoding(Rot6d),
    ///         role(GRIPPER_POS),
    ///     ]))
    ///     .input("task", Text::new(INSTRUCTION))
    ///     .output(Action::new([
    ///         Actuator::new(ACTION_DELTA_POS, 3),
    ///         Actuator::new(ACTION_DELTA_ROT, 6).encoding(Rot6d),
    ///         Actuator::new(ACTION_GRIPPER, 1).range(-1.0, 1.0),
    ///     ]))
    ///     .build();
    /// assert_eq!(spec.output.components.len(), 3);
    /// ```
    pub fn builder() -> ModelSpecBuilder {
        ModelSpecBuilder::default()
    }
}

impl ModelSpecBuilder {
    /// Adds the input `key`, its key in the payload `predict` receives.
    pub fn input(mut self, key: impl Into<String>, input: impl Into<InputNode>) -> Self {
        self.input.insert(key.into(), input.into());
        self
    }

    /// The action the model outputs.
    pub fn output(mut self, output: Action) -> Self {
        self.output = Some(output);
        self
    }

    /// Adds named projections (lossy fits) the model accepts, such as `drop_action`.
    pub fn allow(mut self, allow: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.allow.extend(allow.into_iter().map(Into::into));
        self
    }

    /// How the model paces its actions.
    pub fn timing(mut self, timing: Timing) -> Self {
        self.timing = timing;
        self
    }

    /// The spec, its input a dict of every key added.
    pub fn build(self) -> ModelSpec {
        ModelSpec {
            input: InputNode::Dict(self.input),
            output: self.output.unwrap_or_else(|| Action::new([])),
            allow: self.allow,
            timing: self.timing,
        }
    }
}

/// [`EnvTags`] whose observation is a dict, built one keyed observation at a time.
///
/// A repeated key replaces the earlier observation. A builder given no `action` builds an
/// action of no components. Nothing is checked until the tags are parsed or joined.
#[derive(Debug, Clone, Default, PartialEq)]
#[must_use = "an env tags builder does nothing until it is built"]
pub struct EnvTagsBuilder {
    observation: BTreeMap<String, ObsNode>,
    action: Option<Action>,
}

impl EnvTags {
    /// Tags whose observation is a dict, built key by key; see [`EnvTagsBuilder`].
    ///
    /// ```
    /// use rlmesh_adapters::roles::core::{IMAGE_PRIMARY, INSTRUCTION};
    /// use rlmesh_adapters::roles::manipulation::{
    ///     ACTION_DELTA_POS, ACTION_DELTA_ROT, ACTION_GRIPPER, EEF_POS, EEF_ROT, GRIPPER_POS,
    /// };
    /// use rlmesh_adapters::v1::*;
    ///
    /// let tags = EnvTags::builder()
    ///     .observation("wrist_rgb", ImageTag::new(IMAGE_PRIMARY))
    ///     .observation("ee_pos", StateTag::new(EEF_POS))
    ///     .observation("ee_quat", StateTag::new(EEF_ROT).encoding(RotationEncoding::QuatXyzw))
    ///     .observation("grip", StateTag::new(GRIPPER_POS))
    ///     .observation("goal", TextTag::new(INSTRUCTION))
    ///     .action(Action::new([
    ///         Actuator::new(ACTION_DELTA_POS, 3),
    ///         Actuator::new(ACTION_DELTA_ROT, 3).encoding(RotationEncoding::AxisAngle),
    ///         Actuator::new(ACTION_GRIPPER, 1).range(-1.0, 1.0),
    ///     ]).clip(-1.0, 1.0))
    ///     .build();
    /// assert_eq!(tags.action.clip, Some((-1.0, 1.0)));
    /// ```
    pub fn builder() -> EnvTagsBuilder {
        EnvTagsBuilder::default()
    }
}

impl EnvTagsBuilder {
    /// Adds the observation `key`, its key in the env's dict observation space.
    pub fn observation(mut self, key: impl Into<String>, observation: impl Into<ObsNode>) -> Self {
        self.observation.insert(key.into(), observation.into());
        self
    }

    /// The action layout the env takes.
    pub fn action(mut self, action: Action) -> Self {
        self.action = Some(action);
        self
    }

    /// The tags, their observation a dict of every key added.
    pub fn build(self) -> EnvTags {
        EnvTags {
            observation: ObsNode::Dict(self.observation),
            action: self.action.unwrap_or_else(|| Action::new([])),
        }
    }
}

#[cfg(test)]
mod tests;
