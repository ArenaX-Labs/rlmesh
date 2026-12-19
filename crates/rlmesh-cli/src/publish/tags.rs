//! The tags a publish writes, and what each holds before it: what moves, what
//! is left alone, and what is refused.

use std::io::Write;

use anyhow::{Result, bail};
use serde_json::Value;

use super::source::Reference;
use super::validate::VariantImage;
use crate::cli::PublishArgs;
use crate::image_check::PACKAGE_LABEL;
use crate::render::Style;

pub(super) fn check_tag(tag: &str) -> Result<()> {
    let mut chars = tag.chars();
    let valid = tag.len() <= 128
        && chars
            .next()
            .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'));
    if !valid {
        bail!("{tag:?} is not a valid image tag");
    }
    Ok(())
}

/// The full target references: TARGET, each `--tag` in its repository, then the
/// channel, without repeats.
pub(crate) fn target_tags(args: &PublishArgs) -> Result<(Reference, Vec<String>)> {
    let target = Reference::parse(&args.target)?;
    if target.digest.is_some() || target.tag.is_none() {
        bail!(
            "target {:?} must be REPOSITORY:TAG (an index is published under a tag, not a digest)",
            args.target
        );
    }
    let mut tags = vec![format!(
        "{}:{}",
        target.repository,
        target.tag.as_deref().unwrap_or_default()
    )];
    for tag in args.tags.iter().chain(&args.channel) {
        let tag = tag.trim();
        check_tag(tag)?;
        let full = format!("{}:{tag}", target.repository);
        if !tags.contains(&full) {
            tags.push(full);
        }
    }
    Ok((target, tags))
}

/// The `imagetools create` arguments: every tag, the index annotation, and the
/// sources pinned by digest, in command-line order.
pub(crate) fn create_args(
    tags: &[String],
    annotation: Option<&str>,
    variants: &[VariantImage],
    dry_run: bool,
) -> Vec<String> {
    let mut args = Vec::new();
    if dry_run {
        args.push("--dry-run".to_owned());
    }
    for tag in tags {
        args.push("--tag".to_owned());
        args.push(tag.clone());
    }
    if let Some(annotation) = annotation {
        args.push("--annotation".to_owned());
        args.push(format!("index:{PACKAGE_LABEL}={annotation}"));
    }
    args.extend(variants.iter().map(|variant| variant.child.pinned.clone()));
    args
}

/// What a tag holds before the publish.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Existing {
    /// The registry says there is no such manifest.
    Absent,
    /// It could not be read (auth, transport, a registry error, output that does
    /// not parse), so nothing is known about it; the reason.
    Unreadable(String),
    /// A manifest at `digest`, as stored (`raw`).
    Found { digest: String, raw: Value },
}

/// Where a tag points before the publish, against the index being published.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TagState {
    /// Nothing there yet.
    New,
    /// Not readable; the reason.
    Unreadable(String),
    /// Already this index, at this digest: left as is.
    Unchanged(String),
    /// Another manifest, at this digest.
    Moves(String),
}

/// Whether an existing manifest is the index about to be published.
pub(crate) fn same_index(existing: &Value, index: &Value) -> bool {
    existing == index
}

/// Each tag's state against `index`, the index `imagetools create --dry-run`
/// assembles.
pub(crate) fn tag_states(existing: &[Existing], index: &Value) -> Vec<TagState> {
    existing
        .iter()
        .map(|existing| match existing {
            Existing::Absent => TagState::New,
            Existing::Unreadable(reason) => TagState::Unreadable(reason.clone()),
            Existing::Found { digest, raw } if same_index(raw, index) => {
                TagState::Unchanged(digest.clone())
            }
            Existing::Found { digest, .. } => TagState::Moves(digest.clone()),
        })
        .collect()
}

/// Print each tag's state and return the refusals: TARGET and `--tag` tags name
/// a version and do not move, or get pushed over a state that could not be
/// read, without `--force`; the channel tag (its full reference, unless it is
/// also a version tag) moves, which is its purpose, and says from where.
pub(super) fn report_tags(
    stdout: &mut impl Write,
    style: Style,
    tags: &[String],
    states: &[TagState],
    channel: Option<&str>,
    force: bool,
) -> Result<Vec<String>> {
    let mut refusals = Vec::new();
    let width = tags
        .iter()
        .map(|tag| tag.chars().count())
        .max()
        .unwrap_or(0);
    let version = match &states[0] {
        TagState::Unchanged(digest) => Some(digest.as_str()),
        _ => None,
    };
    writeln!(stdout)?;
    writeln!(stdout, "{}", style.bold("Tags:"))?;
    for (position, (tag, state)) in tags.iter().zip(states).enumerate() {
        let is_channel = channel == Some(tag.as_str());
        let note = match state {
            TagState::New => style.muted("new"),
            TagState::Unchanged(digest) if position == 0 || version == Some(digest.as_str()) => {
                style.muted(&format!("unchanged ({digest}), not pushed again"))
            }
            TagState::Unchanged(digest) => style.muted(&match version {
                Some(version) => {
                    format!("same index at {digest}, re-pointed at {version} (TARGET's digest)")
                }
                None => format!(
                    "same index at {digest}, re-pointed at TARGET's new digest if that differs"
                ),
            }),
            TagState::Moves(digest) if is_channel => format!("moves from {digest} (channel)"),
            TagState::Moves(digest) if force => {
                style.yellow(&format!("moves from {digest} (--force)"))
            }
            TagState::Moves(digest) => {
                refusals.push(format!(
                    "{tag} already points at {digest}, a different index; a version tag does \
                     not move without --force"
                ));
                style.red_bold(&format!("refused: points at {digest}"))
            }
            TagState::Unreadable(reason) if is_channel => {
                style.yellow(&format!("unreadable, overwritten (channel): {reason}"))
            }
            TagState::Unreadable(reason) if force => {
                style.yellow(&format!("unreadable, overwritten (--force): {reason}"))
            }
            TagState::Unreadable(reason) => {
                refusals.push(format!(
                    "{tag} could not be read ({reason}), so it may already hold another \
                     version; a version tag is pushed only where the registry says it is \
                     absent, so fix access to it or pass --force"
                ));
                style.red_bold("refused: could not be read")
            }
        };
        writeln!(stdout, "  {tag:<width$}  {note}")?;
    }
    Ok(refusals)
}

#[cfg(test)]
mod tests;
