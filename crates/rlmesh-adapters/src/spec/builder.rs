//! Nothing is checked until the declaration is parsed or resolved.

use std::collections::BTreeMap;

use super::action::Action;
use super::env_tags::{EnvTags, ObsNode};
use super::model::{InputNode, ModelSpec, Timing};

#[derive(Debug, Clone, Default, PartialEq)]
#[must_use = "a model spec builder does nothing until it is built"]
pub struct ModelSpecBuilder {
    input: BTreeMap<String, InputNode>,
    output: Option<Action>,
    allow: Vec<String>,
    timing: Timing,
}

impl ModelSpec {
    pub fn builder() -> ModelSpecBuilder {
        ModelSpecBuilder::default()
    }
}

impl ModelSpecBuilder {
    pub fn input(mut self, key: impl Into<String>, input: impl Into<InputNode>) -> Self {
        self.input.insert(key.into(), input.into());
        self
    }

    pub fn output(mut self, output: Action) -> Self {
        self.output = Some(output);
        self
    }

    pub fn allow(mut self, allow: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.allow.extend(allow.into_iter().map(Into::into));
        self
    }

    pub fn timing(mut self, timing: Timing) -> Self {
        self.timing = timing;
        self
    }

    pub fn build(self) -> ModelSpec {
        ModelSpec {
            input: InputNode::Dict(self.input),
            output: self.output.unwrap_or_else(|| Action::new([])),
            allow: self.allow,
            timing: self.timing,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
#[must_use = "an env tags builder does nothing until it is built"]
pub struct EnvTagsBuilder {
    observation: BTreeMap<String, ObsNode>,
    action: Option<Action>,
}

impl EnvTags {
    pub fn builder() -> EnvTagsBuilder {
        EnvTagsBuilder::default()
    }
}

impl EnvTagsBuilder {
    pub fn observation(mut self, key: impl Into<String>, observation: impl Into<ObsNode>) -> Self {
        self.observation.insert(key.into(), observation.into());
        self
    }

    pub fn action(mut self, action: Action) -> Self {
        self.action = Some(action);
        self
    }

    pub fn build(self) -> EnvTags {
        EnvTags {
            observation: ObsNode::Dict(self.observation),
            action: self.action.unwrap_or_else(|| Action::new([])),
        }
    }
}

#[cfg(test)]
mod tests;
