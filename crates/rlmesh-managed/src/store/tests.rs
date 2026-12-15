use super::*;

fn store_with(config: Config) -> ProfileStore {
    ProfileStore {
        config,
        config_path: PathBuf::new(),
        credentials: CredentialsStore {
            file: PathBuf::new(),
            keychain: None,
            cached_credentials: BTreeMap::new(),
        },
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
fn file_credentials_replace_rotated_tokens() {
    let directory =
        std::env::temp_dir().join(format!("rlmesh-cli-credential-test-{}", std::process::id()));
    let _ = fs::remove_dir_all(&directory);
    let store = CredentialsStore {
        file: directory.join("credentials.json"),
        keychain: None,
        cached_credentials: BTreeMap::new(),
    };

    store
        .save_file_credentials(
            "default",
            &Credentials {
                access_token: "access_old".to_owned(),
                refresh_token: "refresh_old".to_owned(),
            },
        )
        .unwrap();
    store
        .save_file_credentials(
            "default",
            &Credentials {
                access_token: "access_new".to_owned(),
                refresh_token: "refresh_new".to_owned(),
            },
        )
        .unwrap();

    let credentials = store
        .read_credentials_file()
        .unwrap()
        .remove("default")
        .unwrap();
    assert_eq!(credentials.access_token, "access_new");
    assert_eq!(credentials.refresh_token, "refresh_new");

    fs::remove_dir_all(directory).unwrap();
}

#[derive(Default)]
struct RecordingKeychain {
    items: std::sync::Mutex<BTreeMap<String, String>>,
    calls: std::sync::Mutex<Vec<&'static str>>,
    refuse_writes: bool,
}

impl RecordingKeychain {
    fn take_calls(&self) -> Vec<&'static str> {
        std::mem::take(&mut *self.calls.lock().unwrap())
    }
}

impl Keychain for RecordingKeychain {
    fn read(&self, profile: &str) -> Option<String> {
        self.calls.lock().unwrap().push("read");
        self.items.lock().unwrap().get(profile).cloned()
    }

    fn write(&self, profile: &str, payload: &str) -> bool {
        self.calls.lock().unwrap().push("write");
        if !self.refuse_writes {
            self.items
                .lock()
                .unwrap()
                .insert(profile.to_owned(), payload.to_owned());
        }
        !self.refuse_writes
    }

    fn delete(&self, profile: &str) -> Result<bool> {
        self.calls.lock().unwrap().push("delete");
        Ok(self.items.lock().unwrap().remove(profile).is_some())
    }
}

fn keychain_store(directory: &Path, keychain: &Arc<RecordingKeychain>) -> CredentialsStore {
    CredentialsStore {
        file: directory.join("credentials.json"),
        keychain: Some(keychain.clone()),
        cached_credentials: BTreeMap::new(),
    }
}

fn tokens(access: &str, refresh: &str) -> Credentials {
    Credentials {
        access_token: access.to_owned(),
        refresh_token: refresh.to_owned(),
    }
}

#[test]
fn a_session_refresh_is_two_keychain_reads_and_one_write() {
    let directory = tempfile::tempdir().unwrap();
    let keychain = Arc::new(RecordingKeychain::default());
    let mut store = keychain_store(directory.path(), &keychain);
    store
        .save("default", &tokens("access_old", "refresh_old"))
        .unwrap();
    assert_eq!(keychain.take_calls(), ["write"]);

    let mut store = keychain_store(directory.path(), &keychain);
    assert_eq!(
        store.get("default").unwrap().unwrap().refresh_token,
        "refresh_old"
    );
    store.get("default").unwrap();
    assert_eq!(
        store.reload("default").unwrap().unwrap().refresh_token,
        "refresh_old"
    );
    assert_eq!(
        store
            .save("default", &tokens("access_new", "refresh_new"))
            .unwrap(),
        CredentialStorage::Keychain
    );
    assert_eq!(
        store.get("default").unwrap().unwrap().access_token,
        "access_new"
    );
    assert_eq!(keychain.take_calls(), ["read", "read", "write"]);

    assert!(store.delete("default").unwrap());
    assert!(!store.delete("default").unwrap());
    assert_eq!(keychain.take_calls(), ["delete", "delete"]);
    assert!(!store.file.exists());
}

#[test]
fn a_refused_keychain_write_falls_back_to_the_file() {
    let directory = tempfile::tempdir().unwrap();
    let keychain = Arc::new(RecordingKeychain {
        refuse_writes: true,
        ..RecordingKeychain::default()
    });
    keychain
        .items
        .lock()
        .unwrap()
        .insert("default".to_owned(), "stale".to_owned());
    let mut store = keychain_store(directory.path(), &keychain);

    assert_eq!(
        store.save("default", &tokens("access", "refresh")).unwrap(),
        CredentialStorage::File(store.file.clone())
    );
    assert_eq!(keychain.take_calls(), ["write", "delete"]);
    let mut fresh = keychain_store(directory.path(), &keychain);
    assert_eq!(
        fresh.get("default").unwrap().unwrap().refresh_token,
        "refresh"
    );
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
