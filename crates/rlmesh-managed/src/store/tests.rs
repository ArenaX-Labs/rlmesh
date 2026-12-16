use super::*;

fn credentials_in(directory: &Path) -> CredentialsStore {
    CredentialsStore {
        file: directory.join("credentials.json"),
        cached_credentials: BTreeMap::new(),
    }
}

fn tokens(access: &str, refresh: &str) -> Credentials {
    Credentials {
        access_token: access.to_owned(),
        refresh_token: refresh.to_owned(),
    }
}

fn store_with(config: Config) -> ProfileStore {
    ProfileStore {
        config,
        config_path: PathBuf::new(),
        credentials: credentials_in(Path::new("")),
        api_key: None,
    }
}

#[cfg(unix)]
#[test]
fn write_private_keeps_credentials_owner_only() {
    use std::os::unix::fs::PermissionsExt;

    let dir = std::env::temp_dir().join(format!("rlmesh-cli-private-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let path = dir.join("nested").join("credentials.json");
    let mode = |path: &Path| fs::metadata(path).unwrap().permissions().mode() & 0o777;

    write_private(&path, b"{}").unwrap();
    assert_eq!(mode(&path), 0o600);
    assert_eq!(mode(path.parent().unwrap()), 0o700);
    assert_eq!(fs::read(&path).unwrap(), b"{}");

    write_private(&path, b"{\"rotated\":true}").unwrap();
    assert_eq!(mode(&path), 0o600);
    assert_eq!(fs::read(&path).unwrap(), b"{\"rotated\":true}");

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn profile_resolution_applies_overrides_and_defaults() {
    let config = Config {
        default_profile: Some("staging".to_owned()),
        profiles: BTreeMap::from([(
            "staging".to_owned(),
            Profile {
                platform_url: Some("staging.example.com/".to_owned()),
                ..Profile::default()
            },
        )]),
    };
    let store = store_with(config);

    let resolved = store.resolve_login(None, None).unwrap();
    assert_eq!(resolved.name, "staging");
    assert_eq!(
        resolved.platform_url.as_deref(),
        Some("https://staging.example.com")
    );

    let overridden = store
        .resolve_login(Some("development"), Some("localhost:3000"))
        .unwrap();
    assert_eq!(overridden.name, "development");
    assert_eq!(
        overridden.platform_url.as_deref(),
        Some("http://localhost:3000")
    );
}

#[test]
fn every_profile_defaults_to_the_hosted_platform() {
    let store = store_with(Config::default());

    assert_eq!(
        store
            .resolve_login(Some("bench"), None)
            .unwrap()
            .platform_url
            .as_deref(),
        Some(DEFAULT_PLATFORM_URL)
    );
    assert_eq!(
        store
            .resolve_login(None, None)
            .unwrap()
            .platform_url
            .as_deref(),
        Some(DEFAULT_PLATFORM_URL)
    );
}

#[test]
fn credentials_round_trip_through_the_file_per_profile() {
    let directory = tempfile::tempdir().unwrap();
    let mut store = credentials_in(directory.path());
    assert!(store.get("default").unwrap().is_none());

    store
        .save("default", &tokens("access_old", "refresh_old"))
        .unwrap();
    store
        .save("bench", &tokens("access_b", "refresh_b"))
        .unwrap();
    store
        .save("default", &tokens("access_new", "refresh_new"))
        .unwrap();

    let mut fresh = credentials_in(directory.path());
    let default = fresh.get("default").unwrap().unwrap();
    assert_eq!(default.access_token, "access_new");
    assert_eq!(default.refresh_token, "refresh_new");
    assert_eq!(
        fresh.get("bench").unwrap().unwrap().refresh_token,
        "refresh_b"
    );

    assert!(fresh.delete("default").unwrap());
    assert!(!fresh.delete("default").unwrap());
    assert!(fresh.get("default").unwrap().is_none());
    assert!(fresh.file.exists());
    assert!(fresh.delete("bench").unwrap());
    assert!(!fresh.file.exists());
}

#[test]
fn a_reload_sees_another_process_rotate_the_session() {
    let directory = tempfile::tempdir().unwrap();
    let mut store = credentials_in(directory.path());
    store
        .save("default", &tokens("access_old", "refresh_old"))
        .unwrap();
    credentials_in(directory.path())
        .save("default", &tokens("access_new", "refresh_new"))
        .unwrap();

    assert_eq!(
        store.get("default").unwrap().unwrap().refresh_token,
        "refresh_old"
    );
    assert_eq!(
        store.reload("default").unwrap().unwrap().refresh_token,
        "refresh_new"
    );
}

#[cfg(unix)]
#[test]
fn a_credential_file_others_can_read_is_made_owner_only() {
    use std::os::unix::fs::PermissionsExt;

    let directory = tempfile::tempdir().unwrap();
    let mut store = credentials_in(directory.path());
    store.save("default", &tokens("access", "refresh")).unwrap();
    fs::set_permissions(&store.file, fs::Permissions::from_mode(0o644)).unwrap();

    let mut fresh = credentials_in(directory.path());
    assert_eq!(
        fresh.get("default").unwrap().unwrap().refresh_token,
        "refresh"
    );
    let mode = fs::metadata(&store.file).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o600);
}

#[cfg(unix)]
#[test]
fn a_linked_credential_file_is_refused() {
    let directory = tempfile::tempdir().unwrap();
    let elsewhere = tempfile::tempdir().unwrap();
    credentials_in(elsewhere.path())
        .save("default", &tokens("access", "refresh"))
        .unwrap();
    let mut store = credentials_in(directory.path());
    std::os::unix::fs::symlink(elsewhere.path().join("credentials.json"), &store.file).unwrap();

    let error = format!("{:#}", store.get("default").unwrap_err());
    assert!(error.contains("symbolic link"), "{error}");
    let error = format!(
        "{:#}",
        store.save("default", &tokens("a", "r")).unwrap_err()
    );
    assert!(error.contains("symbolic link"), "{error}");
    assert!(store.file.is_symlink());
}

#[test]
fn profile_toml_contains_identity_but_not_credentials() {
    let config = Config {
        default_profile: Some("default".to_owned()),
        profiles: BTreeMap::from([(
            "default".to_owned(),
            Profile {
                platform_url: Some(DEFAULT_PLATFORM_URL.to_owned()),
                registry_host: None,
                token_endpoint: Some("https://id.example.com/token".to_owned()),
                identity: Some(Identity {
                    user_id: "user_123".to_owned(),
                    email: "dev@example.com".to_owned(),
                    display_name: "Dev User".to_owned(),
                    organization_id: "org_123".to_owned(),
                    organization_name: "Dev Org".to_owned(),
                }),
            },
        )]),
    };

    let text = toml::to_string(&config).unwrap();
    assert!(text.contains("user_123"));
    assert!(!text.contains("access_token"));
    assert!(!text.contains("refresh_token"));
}

#[test]
fn registry_host_moves_to_the_latest_profile() {
    let mut store = store_with(Config {
        default_profile: Some("default".to_owned()),
        profiles: BTreeMap::from([
            ("default".to_owned(), Profile::default()),
            ("bench".to_owned(), Profile::default()),
        ]),
    });
    store
        .config
        .set_registry_host("default", "registry.rlmesh.dev")
        .unwrap();
    store
        .config
        .set_registry_host("bench", "registry.rlmesh.dev")
        .unwrap();

    assert_eq!(
        store.resolve_registry("registry.rlmesh.dev").unwrap().name,
        "bench"
    );
    assert!(store.config.profiles["default"].registry_host.is_none());
    assert!(
        store
            .config
            .set_registry_host("missing", "registry.rlmesh.dev")
            .is_err()
    );
}
