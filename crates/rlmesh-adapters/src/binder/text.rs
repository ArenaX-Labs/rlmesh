use std::collections::BTreeMap;

use crate::binder::bind::{Result, err, reject_referenced_unknown};
use crate::binder::error::ErrorCode;
use crate::binder::fmt::{quoted, quoted_keys};
use crate::binder::path::NodePath;
use crate::binder::plan::TextPlan;
use crate::spec::{EnvText, Text, TextContainer};

pub(super) fn plan_text(
    model_input: &Text,
    placement: NodePath,
    texts_by_role: &BTreeMap<String, &EnvText>,
    unknown_roles: &BTreeMap<String, String>,
) -> Result<TextPlan> {
    let env_text = texts_by_role.get(&model_input.role).copied();
    if env_text.is_none() {
        reject_referenced_unknown(&model_input.role, &placement, unknown_roles)?;
        if model_input.fill.is_none() {
            return Err(err(
                ErrorCode::MissingRole,
                format!(
                    "model input {} needs text role {} but the env offers {} and no \
                 fill is set",
                    quoted(&placement.to_string()),
                    quoted(&model_input.role),
                    quoted_keys(texts_by_role)
                ),
            ));
        }
    }
    Ok(TextPlan {
        placement,
        source: env_text.map(|text| text.source.clone()),
        list: model_input.container == TextContainer::List,
        fill: model_input.fill.clone(),
    })
}
