use crate::advisory::Advisory;
use crate::binder::bind::{Result, err};
use crate::binder::error::ErrorCode;
use crate::binder::fmt::quoted;
use crate::binder::path::NodePath;
use crate::binder::plan::CustomPlan;
use crate::spec::CustomEncoding;

pub(super) fn plan_custom(
    transform: &str,
    placement: NodePath,
    trust_entrypoints: bool,
) -> Result<CustomPlan> {
    if !trust_entrypoints {
        return Err(err(
            ErrorCode::UntrustedEntrypoint,
            format!(
                "custom input {} references entrypoint {}; pass \
             resolve(..., trust_entrypoints=True) to allow importing it",
                quoted(&placement.to_string()),
                quoted(transform)
            ),
        ));
    }
    let placement_key = placement.to_string();
    Ok(CustomPlan {
        placement,
        placement_key,
        transform: transform.to_owned(),
    })
}

/// Its functions stay with the author, and two that undo each other can both be the wrong way round.
pub(super) fn own_packing(of: &str, encoding: &CustomEncoding) -> Advisory {
    let named = match encoding.name.as_str() {
        "custom" => String::new(),
        name => format!(" {}", quoted(name)),
    };
    Advisory::info(format!(
        "{of}: the spec's own encoding{named} repacks {}, and nothing checks that \
         it is the packing the model was trained on. Put a turn you know through it and \
         compare",
        encoding.base.as_str()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_custom_entrypoint_is_refused_unless_trusted() {
        let at = || NodePath::root().push_key("feat");
        let error = plan_custom("pkg.mod:fn", at(), false).expect_err("untrusted");
        assert_eq!(error.code, ErrorCode::UntrustedEntrypoint);
        let plan = plan_custom("pkg.mod:fn", at(), true).expect("trusted");
        assert_eq!(plan.transform, "pkg.mod:fn");
    }
}
