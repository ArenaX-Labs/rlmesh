use super::*;
use crate::publish::imagetools::Imagetools;
use crate::publish::media::OCI_INDEX;
use crate::publish::testing::*;
use serde_json::json;

fn tag_line<'a>(out: &'a str, tag: &str) -> &'a str {
    out.lines()
        .find(|line| line.trim_start().starts_with(&format!("{tag} ")))
        .unwrap_or_else(|| panic!("no tag line for {tag} in:\n{out}"))
}

#[test]
fn version_tags_do_not_move_without_force_and_channels_say_where_from() {
    let registry = three_variants();
    let mut publish = args("reg.example/ns/pi0:v3", SOURCES);
    publish.tags = vec!["v3.0".to_owned()];
    publish.channel = Some("latest".to_owned());
    let (result, out) = run(&registry, &publish);
    assert_eq!(result.unwrap(), 0, "{out}");
    assert!(
        tag_line(&out, "reg.example/ns/pi0:v3").ends_with(" new"),
        "{out}"
    );
    let v3 = registry.digest_of("reg.example/ns/pi0:v3");
    for tag in ["reg.example/ns/pi0:v3.0", "reg.example/ns/pi0:latest"] {
        assert_eq!(registry.digest_of(tag), v3, "{tag}");
    }
    assert_eq!(
        registry.created.borrow()[2],
        [
            "--tag",
            "reg.example/ns/pi0:v3.0",
            "--tag",
            "reg.example/ns/pi0:latest",
            &format!("reg.example/ns/pi0@{v3}"),
        ]
    );
    assert_eq!(registry.pushes(), 2);
    let (result, out) = run(&registry, &publish);
    assert_eq!(result.unwrap(), 0, "{out}");
    assert!(
        tag_line(&out, "reg.example/ns/pi0:v3")
            .ends_with(&format!(" unchanged ({v3}), not pushed again")),
        "{out}"
    );
    assert!(
        out.contains(&format!(
            "Already published reg.example/ns/pi0@{v3}; every tag holds this index"
        )),
        "{out}"
    );
    assert_eq!(registry.pushes(), 2);

    let mut other = args("reg.example/ns/pi0:v3", &SOURCES[..2]);
    other.channel = Some("latest".to_owned());
    other.dry_run = true;
    let (result, out) = run(&registry, &other);
    let error = format!("{:#}", result.unwrap_err());
    assert!(
        error.contains(&format!(
            "reg.example/ns/pi0:v3 already points at {v3}, a different index; a version tag \
                 does not move without --force"
        )),
        "{error}"
    );
    assert!(
        out.contains("(nothing pushed)"),
        "the index is shown: {out}"
    );
    assert!(
        tag_line(&out, "reg.example/ns/pi0:v3").ends_with(&format!("refused: points at {v3}")),
        "{out}"
    );
    assert!(
        tag_line(&out, "reg.example/ns/pi0:latest")
            .ends_with(&format!("moves from {v3} (channel)")),
        "{out}"
    );
    other.dry_run = false;
    assert!(run(&registry, &other).0.is_err());
    assert_eq!(registry.pushes(), 2, "nothing is pushed");
    other.force = true;
    let (result, out) = run(&registry, &other);
    assert_eq!(result.unwrap(), 0, "{out}");
    assert!(
        tag_line(&out, "reg.example/ns/pi0:v3").ends_with(&format!("moves from {v3} (--force)")),
        "{out}"
    );
    assert_eq!(registry.pushes(), 4);
    assert_eq!(
        registry.digest_of("reg.example/ns/pi0:latest"),
        registry.digest_of("reg.example/ns/pi0:v3")
    );

    let mut next = args("reg.example/ns/pi0:v4", SOURCES);
    next.channel = Some("latest".to_owned());
    let (result, out) = run(&registry, &next);
    assert_eq!(result.unwrap(), 0, "{out}");
    assert!(
        tag_line(&out, "reg.example/ns/pi0:v4").ends_with(" new"),
        "{out}"
    );
    assert!(
        tag_line(&out, "reg.example/ns/pi0:latest").contains("moves from"),
        "{out}"
    );

    let mut same = args("reg.example/ns/pi0:latest", &SOURCES[..1]);
    same.channel = Some("latest".to_owned());
    let error = format!("{:#}", run(&registry, &same).0.unwrap_err());
    assert!(error.contains("does not move without --force"), "{error}");
}

#[test]
fn an_unreadable_version_tag_is_refused_without_force() {
    let registry = three_variants();
    let tag = "reg.example/ns/pi0:v5";
    for (canned, reason) in [
        (
            "ERROR: unexpected status from HEAD request to \
                 https://reg.example/v2/ns/pi0/manifests/v5: 401 Unauthorized",
            "401 Unauthorized",
        ),
        (
            "ERROR: failed to do request: Head \"https://reg.example/v2/ns/pi0/manifests/v5\": \
                 dial tcp: i/o timeout",
            "i/o timeout",
        ),
        (
            "ERROR: failed to authorize: failed to fetch oauth token: unexpected status from \
                 GET request to https://reg.example/token: 404 Not Found",
            "token: 404 Not Found",
        ),
        ("<html>bad gateway</html>", "is not JSON"),
    ] {
        registry.insert_raw(tag, canned);
        let mut publish = args(tag, SOURCES);
        publish.dry_run = true;
        let (result, out) = run(&registry, &publish);
        let error = format!("{:#}", result.unwrap_err());
        assert!(
            error.contains(&format!("{tag} could not be read (")) && error.contains(reason),
            "{reason:?} not in:\n{error}"
        );
        assert!(error.contains("pass --force"), "{error}");
        assert!(
            tag_line(&out, tag).ends_with("refused: could not be read"),
            "{out}"
        );
        publish.dry_run = false;
        assert!(run(&registry, &publish).0.is_err());
        assert_eq!(registry.pushes(), 0, "nothing is pushed");
    }
    registry.manifests.borrow_mut().remove(tag);
    let mut publish = args(tag, SOURCES);
    publish.dry_run = true;
    let (result, out) = run(&registry, &publish);
    assert_eq!(result.unwrap(), 0, "{out}");
    assert!(tag_line(&out, tag).ends_with(" new"), "{out}");

    registry.insert_raw(tag, "ERROR: unexpected status: 401 Unauthorized");
    let channel = "reg.example/ns/pi0:latest";
    registry.insert_raw(channel, "ERROR: unexpected status: 503 Service Unavailable");
    publish.dry_run = false;
    publish.channel = Some("latest".to_owned());
    let (result, out) = run(&registry, &publish);
    let error = format!("{:#}", result.unwrap_err());
    assert!(
        error.contains(&format!("{tag} could not be read")),
        "{error}"
    );
    assert!(
        !error.contains(channel),
        "the channel is not refused: {error}"
    );
    publish.force = true;
    let (result, out2) = run(&registry, &publish);
    assert_eq!(result.unwrap(), 0, "{out2}");
    assert!(
        tag_line(&out2, tag).ends_with(
            "unreadable, overwritten (--force): ERROR: unexpected status: 401 Unauthorized"
        ),
        "{out2}"
    );
    for out in [&out, &out2] {
        assert!(
            tag_line(out, channel).ends_with(
                "unreadable, overwritten (channel): ERROR: unexpected status: 503 Service \
                     Unavailable"
            ),
            "{out}"
        );
    }
    assert_eq!(registry.pushes(), 2);
    assert_eq!(registry.digest_of(channel), registry.digest_of(tag));
}

#[test]
fn an_existing_index_is_unchanged_only_when_every_field_matches() {
    let registry = three_variants();
    let target = "reg.example/ns/pi0:v3";
    let (result, out) = run(&registry, &args(target, SOURCES));
    assert_eq!(result.unwrap(), 0, "{out}");
    let stored: Value = serde_json::from_str(&registry.raw(target).unwrap()).unwrap();

    let assembled = registry.digest_of(target);

    let reordered = format!(
        "{{\"manifests\":{},\"schemaVersion\":2,\"mediaType\":\"{OCI_INDEX}\"}}",
        stored["manifests"]
    );
    let version = sha256(&reordered);
    assert_ne!(version, assembled);
    registry.store("reg.example/ns/pi0:latest", &registry.raw(target).unwrap());
    registry.store(target, &reordered);
    let mut publish = args(target, SOURCES);
    publish.tags = vec!["v3.0".to_owned()];
    publish.channel = Some("latest".to_owned());
    let (result, out) = run(&registry, &publish);
    assert_eq!(result.unwrap(), 0, "{out}");
    assert!(tag_line(&out, target).contains("unchanged"), "{out}");
    assert!(
        tag_line(&out, "reg.example/ns/pi0:latest").ends_with(&format!(
            "same index at {assembled}, re-pointed at {version} (TARGET's digest)"
        )),
        "{out}"
    );
    let created = registry.created.borrow().last().unwrap().clone();
    assert_eq!(
        created,
        [
            "--tag",
            "reg.example/ns/pi0:v3.0",
            "--tag",
            "reg.example/ns/pi0:latest",
            &format!("reg.example/ns/pi0@{version}"),
        ]
    );
    for tag in [
        target,
        "reg.example/ns/pi0:v3.0",
        "reg.example/ns/pi0:latest",
    ] {
        assert_eq!(registry.digest_of(tag), version, "{tag}");
        assert_eq!(registry.raw(tag).unwrap(), reordered, "{tag}");
    }
    assert!(
        out.contains(&format!("Published reg.example/ns/pi0@{version}")),
        "{out}"
    );
    assert!(
        out.contains(&format!("unchanged {target} (already {version})")),
        "{out}"
    );
    assert!(out.contains("tagged reg.example/ns/pi0:v3.0"), "{out}");
    assert!(
        out.contains("re-pointed reg.example/ns/pi0:latest"),
        "{out}"
    );
    let pushes = registry.pushes();
    let (result, out) = run(&registry, &publish);
    assert_eq!(result.unwrap(), 0, "{out}");
    assert!(out.contains("Already published"), "{out}");
    assert_eq!(registry.pushes(), pushes);

    // An index with a subject or artifactType is a different index even though docker's .Manifest view hides both.
    for (field, value) in [
        (
            "subject",
            json!({"mediaType": "application/vnd.oci.image.manifest.v1+json",
                   "digest": digest('s'), "size": 7}),
        ),
        ("artifactType", json!("application/vnd.example.sbom")),
    ] {
        let mut carrying = stored.clone();
        carrying[field] = value;
        registry.set_raw_at_digest(target, &carrying.to_string());
        let error = format!(
            "{:#}",
            run(&registry, &args(target, SOURCES)).0.unwrap_err()
        );
        assert!(
            error.contains(&format!(
                "{target} already points at {version}, a different index"
            )),
            "{field}: {error}"
        );
    }
    let mut resized = stored.clone();
    resized["manifests"][0]["size"] = Value::from(1);
    registry.set_raw_at_digest(target, &resized.to_string());
    assert!(run(&registry, &args(target, SOURCES)).0.is_err());
}

#[test]
fn target_must_be_a_tag_and_extra_tags_join_its_repository() {
    let mut publish = args("localhost:5000/ns/pi0:v3", &["s"]);
    publish.tags = vec!["v3".to_owned(), "v3.0".to_owned()];
    publish.channel = Some("latest".to_owned());
    let (_, tags) = target_tags(&publish).unwrap();
    assert_eq!(
        tags,
        [
            "localhost:5000/ns/pi0:v3",
            "localhost:5000/ns/pi0:v3.0",
            "localhost:5000/ns/pi0:latest"
        ]
    );
    assert!(target_tags(&args("ns/pi0", &["s"])).is_err());
    assert!(target_tags(&args(&format!("ns/pi0@{}", digest('a')), &["s"])).is_err());
    publish.channel = Some("not/a/tag".to_owned());
    assert!(target_tags(&publish).is_err());
}
