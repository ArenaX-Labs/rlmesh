//! What `rlmesh --version` and `rlmesh version` say about this build: its
//! version and what kind of build it is.

use std::sync::LazyLock;

use rlmesh::BuildSource;

/// This build's `--version` text, after the `rlmesh` clap prints first.
pub(crate) static VERSION_LINE: LazyLock<String> = LazyLock::new(|| {
    let info = rlmesh::build_info();
    version_line(info.version, info.build_source, info.git)
});

/// `0.2.0` for a release build, `0.2.0 (1a2b3c4d5e6f)` for a dev build of that
/// commit, else the version with its build kind.
pub(crate) fn version_line(version: &str, source: BuildSource, git: Option<&str>) -> String {
    match (source, git) {
        (BuildSource::Release, _) => version.to_owned(),
        (BuildSource::Git, Some(git)) => format!("{version} ({git})"),
        _ => format!("{version} ({})", build_kind(source, git)),
    }
}

/// What kind of build this is: a release build, a dev build of a commit
/// (`RLMESH_RELEASE_BUILD=1` makes a release build from a checkout), or a
/// package build. Builds talk to each other when their session wire revisions
/// match, whatever their kind.
pub(crate) fn build_kind(source: BuildSource, git: Option<&str>) -> String {
    match (source, git) {
        (BuildSource::Release, _) => "release build".to_owned(),
        (BuildSource::Git, Some(git)) => format!("dev build of {git}"),
        (BuildSource::Git, None) => "dev build".to_owned(),
        _ => "package build".to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_version_line_is_the_version_and_where_the_build_came_from() {
        assert_eq!(
            version_line("0.2.0-rc.1", BuildSource::Release, Some("1a2b3c4d5e6f")),
            "0.2.0-rc.1"
        );
        assert_eq!(
            version_line("0.2.0-alpha.6", BuildSource::Git, Some("1a2b3c4d5e6f")),
            "0.2.0-alpha.6 (1a2b3c4d5e6f)"
        );
        assert_eq!(
            version_line("0.2.0-alpha.6", BuildSource::Git, None),
            "0.2.0-alpha.6 (dev build)"
        );
        assert_eq!(
            version_line("0.2.0-alpha.6", BuildSource::Package, None),
            "0.2.0-alpha.6 (package build)"
        );
    }

    #[test]
    fn the_build_kind_names_the_commit_of_a_dev_build() {
        assert_eq!(
            build_kind(BuildSource::Git, Some("1a2b3c4d5e6f")),
            "dev build of 1a2b3c4d5e6f"
        );
        assert_eq!(build_kind(BuildSource::Release, None), "release build");
    }

    #[test]
    fn this_build_is_described_by_its_own_identity() {
        let info = rlmesh::build_info();
        assert_eq!(
            *VERSION_LINE,
            version_line(info.version, info.build_source, info.git)
        );
        assert!(VERSION_LINE.starts_with(info.version));
    }
}
