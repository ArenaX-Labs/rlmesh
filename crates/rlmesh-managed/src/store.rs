//! The CLI's profile store: `config.toml` (profiles, the default, each
//! profile's platform and cached identity) and the credentials, kept in an
//! owner-only `credentials.json`.

#![allow(missing_docs)]

use super::http::normalize_base_url;
use super::settings::Settings;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fmt, fs,
    io::{Read, Write},
    path::{Path, PathBuf},
};

const APP_NAME: &str = "rlmesh";
pub(crate) const DEFAULT_PLATFORM_URL: &str = "https://api.rlmesh.dev";

#[derive(Debug, Serialize, Deserialize, Default, Clone)]
pub struct Profile {
    #[serde(default)]
    pub platform_url: Option<String>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub registry_host: Option<String>,

    /// The token endpoint the profile signed in against; refreshes refuse
    /// to send the stored session to another host.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_endpoint: Option<String>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identity: Option<Identity>,
}

#[derive(Debug, Serialize, Deserialize, Default, Clone)]
pub struct Config {
    #[serde(default)]
    pub default_profile: Option<String>,

    #[serde(default)]
    pub profiles: BTreeMap<String, Profile>,
}

impl Config {
    pub fn load(settings: &Settings) -> Result<Self> {
        let path = config_path(settings)?;
        match fs::read_to_string(&path) {
            Ok(text) => {
                toml::from_str(&text).with_context(|| format!("parsing config {}", path.display()))
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(err) => Err(err).with_context(|| format!("reading config {}", path.display())),
        }
    }

    fn set_registry_host(&mut self, profile: &str, host: &str) -> Result<()> {
        if !self.profiles.contains_key(profile) {
            bail!("no profile named {profile:?}");
        }
        for (name, configured_profile) in &mut self.profiles {
            if name == profile {
                configured_profile.registry_host = Some(host.to_owned());
            } else if configured_profile.registry_host.as_deref() == Some(host) {
                configured_profile.registry_host = None;
            }
        }
        Ok(())
    }

    fn save_to(&self, path: &Path) -> Result<()> {
        let text = toml::to_string_pretty(self).context("serializing config")?;
        write_private(path, text.as_bytes())
            .with_context(|| format!("writing config {}", path.display()))
    }

    pub fn profile_name(&self, flag: Option<&str>) -> String {
        flag.map(str::to_owned)
            .or_else(|| self.default_profile.clone())
            .unwrap_or_else(|| "default".to_owned())
    }

    fn is_effective_default(&self, name: &str) -> bool {
        self.default_profile.as_deref().unwrap_or("default") == name
    }
}

#[derive(Debug, Serialize, Deserialize, Default, Clone, PartialEq, Eq)]
#[serde(default)]
pub struct Identity {
    pub user_id: String,
    pub email: String,
    pub display_name: String,
    /// The identity provider's organization id (the `providerId` the
    /// platform reports and the id the refresh grant switches on).
    pub organization_id: String,
    pub organization_name: String,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct Credentials {
    pub access_token: String,
    pub refresh_token: String,
}

impl fmt::Debug for Credentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Credentials")
            .field("access_token", &"[REDACTED]")
            .field("refresh_token", &"[REDACTED]")
            .finish()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CredentialStatus {
    SignedOut,
    Incomplete,
    SignedIn,
    /// `RLMESH_API_KEY` is set; no profile session is involved.
    ApiKey,
}

impl CredentialStatus {
    /// The stable machine-readable name used by `--json` outputs.
    pub fn label(self) -> &'static str {
        match self {
            Self::SignedOut => "signed_out",
            Self::Incomplete => "incomplete",
            Self::SignedIn => "signed_in",
            Self::ApiKey => "api_key",
        }
    }

    fn from_credentials(credentials: Option<&Credentials>) -> Self {
        let Some(credentials) = credentials else {
            return Self::SignedOut;
        };

        match (
            credentials.access_token.trim().is_empty(),
            credentials.refresh_token.trim().is_empty(),
        ) {
            (false, false) => Self::SignedIn,
            _ => Self::Incomplete,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ResolvedProfile {
    pub name: String,
    pub platform_url: Option<String>,
    pub token_endpoint: Option<String>,
    pub identity: Option<Identity>,
    pub is_default: bool,
}

impl ResolvedProfile {
    pub fn login_hint(&self) -> String {
        if self.is_default {
            "rlmesh login".to_owned()
        } else if self
            .platform_url
            .as_deref()
            .is_some_and(|platform| !platform.is_empty())
        {
            format!("rlmesh login --profile {}", self.name)
        } else {
            format!("rlmesh login --profile {} --platform <url>", self.name)
        }
    }
}

/// The profiles and their credentials, loaded once per process.
#[derive(Clone)]
pub struct ProfileStore {
    config: Config,
    config_path: PathBuf,
    credentials: CredentialsStore,
    api_key: Option<(String, String)>,
}

impl ProfileStore {
    pub fn load(settings: &Settings) -> Result<Self> {
        Ok(Self {
            config: Config::load(settings)?,
            config_path: config_path(settings)?,
            credentials: CredentialsStore::load(settings)?,
            api_key: settings.api_key.as_ref().map(|key| {
                (
                    key.clone(),
                    settings
                        .platform_url
                        .clone()
                        .unwrap_or_else(|| DEFAULT_PLATFORM_URL.to_owned()),
                )
            }),
        })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    /// The API key and platform URL from the environment, when set. Commands
    /// that talk to the platform use these instead of a profile session.
    pub fn api_key(&self) -> Option<(&str, &str)> {
        self.api_key
            .as_ref()
            .map(|(key, platform)| (key.as_str(), platform.as_str()))
    }

    fn save_config(&self) -> Result<()> {
        self.config.save_to(&self.config_path)
    }

    pub fn resolve(&self, profile_override: Option<&str>) -> ResolvedProfile {
        let name = self.config.profile_name(profile_override);
        let profile = self.config.profiles.get(&name);

        ResolvedProfile {
            platform_url: profile
                .and_then(|profile| profile.platform_url.as_deref())
                .map(normalize_base_url),
            token_endpoint: profile.and_then(|profile| profile.token_endpoint.clone()),
            identity: profile.and_then(|profile| profile.identity.clone()),
            is_default: self.config.is_effective_default(&name),
            name,
        }
    }

    pub fn resolve_login(
        &self,
        profile_override: Option<&str>,
        platform_override: Option<&str>,
    ) -> Result<ResolvedProfile> {
        let mut profile = self.resolve(profile_override);
        profile.platform_url = match platform_override {
            Some(platform) => Some(normalize_base_url(platform)),
            None => profile
                .platform_url
                .take()
                .or_else(|| Some(DEFAULT_PLATFORM_URL.to_owned())),
        };

        if profile.platform_url.as_deref().is_none_or(str::is_empty) {
            bail!(
                "profile {:?} has no platform; run `{}`",
                profile.name,
                profile.login_hint()
            );
        }

        Ok(profile)
    }

    pub fn credential_status(&mut self, profile: &str) -> Result<CredentialStatus> {
        let credentials = self.credentials.get(profile)?;
        Ok(CredentialStatus::from_credentials(credentials.as_ref()))
    }

    pub fn credentials(&mut self, profile: &str) -> Result<Option<Credentials>> {
        self.credentials.get(profile)
    }

    /// Re-reads the credential store, bypassing this process's cache, so a
    /// rotation done by another process is seen.
    pub fn reload_credentials(&mut self, profile: &str) -> Result<Option<Credentials>> {
        self.credentials.reload(profile)
    }

    /// The owner-only file holding every profile's tokens.
    pub fn credentials_path(&self) -> &Path {
        &self.credentials.file
    }

    /// The per-profile lock file that serializes session refreshes across
    /// processes; lives next to the credential file.
    pub fn lock_path(&self, profile: &str) -> PathBuf {
        let name: String = profile
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        self.credentials.file.with_file_name(format!("{name}.lock"))
    }

    pub fn record_login(
        &mut self,
        profile: &ResolvedProfile,
        identity: Option<Identity>,
        credentials: &Credentials,
    ) -> Result<()> {
        let platform_url = profile
            .platform_url
            .clone()
            .context("cannot record a login without a platform")?;
        let configured_profile = self
            .config
            .profiles
            .entry(profile.name.clone())
            .or_default();
        configured_profile.platform_url = Some(platform_url);
        configured_profile.token_endpoint = profile.token_endpoint.clone();
        if let Some(identity) = identity {
            configured_profile.identity = Some(identity);
        }

        if self.config.default_profile.is_none() {
            self.config.default_profile = Some(profile.name.clone());
        }

        self.save_config()?;
        self.credentials.save(&profile.name, credentials)
    }

    pub fn replace_credentials(&mut self, profile: &str, credentials: &Credentials) -> Result<()> {
        self.credentials.save(profile, credentials)
    }

    pub fn set_registry_host(&mut self, profile: &str, host: &str) -> Result<()> {
        self.config.set_registry_host(profile, host)?;
        self.save_config()
    }

    pub fn resolve_registry(&self, host: &str) -> Option<ResolvedProfile> {
        self.config
            .profiles
            .iter()
            .find(|(_, profile)| profile.registry_host.as_deref() == Some(host))
            .map(|(name, _)| self.resolve(Some(name)))
    }

    pub fn registry_profiles(&self) -> impl Iterator<Item = &Profile> {
        self.config
            .profiles
            .values()
            .filter(|profile| profile.registry_host.is_some())
    }

    pub fn update_identity(&mut self, profile: &str, identity: Identity) -> Result<()> {
        let configured_profile = self
            .config
            .profiles
            .get_mut(profile)
            .with_context(|| format!("no profile named {profile:?}"))?;
        configured_profile.identity = Some(identity);
        self.save_config()
    }

    pub fn logout(&mut self, profile: &str) -> Result<bool> {
        self.credentials.delete(profile)
    }

    pub fn set_default(&mut self, name: &str) -> Result<()> {
        if !self.config.profiles.contains_key(name) {
            bail!("no profile named {name:?}; run `rlmesh login --profile <name>` to create it");
        }

        self.config.default_profile = Some(name.to_owned());
        self.save_config()
    }

    pub fn remove(&mut self, name: &str) -> Result<(bool, bool)> {
        let credentials_removed = self.credentials.delete(name)?;
        let profile_removed = self.config.profiles.remove(name).is_some();
        let default_cleared =
            profile_removed && self.config.default_profile.as_deref() == Some(name);

        if default_cleared {
            self.config.default_profile = None;
        }
        if profile_removed {
            self.save_config()?;
        }

        Ok((profile_removed || credentials_removed, default_cleared))
    }
}

#[derive(Clone)]
struct CredentialsStore {
    file: PathBuf,
    cached_credentials: BTreeMap<String, Credentials>,
}

impl CredentialsStore {
    fn load(settings: &Settings) -> Result<Self> {
        Ok(Self {
            file: credentials_path(settings)?,
            cached_credentials: BTreeMap::new(),
        })
    }

    fn save(&mut self, profile: &str, credentials: &Credentials) -> Result<()> {
        let mut credentials_by_profile = self.read_credentials_file()?;
        credentials_by_profile.insert(profile.to_owned(), credentials.clone());
        self.write_credentials_file(credentials_by_profile)?;
        self.cached_credentials
            .insert(profile.to_owned(), credentials.clone());
        Ok(())
    }

    fn reload(&mut self, profile: &str) -> Result<Option<Credentials>> {
        self.cached_credentials.remove(profile);
        self.get(profile)
    }

    fn get(&mut self, profile: &str) -> Result<Option<Credentials>> {
        if let Some(credentials) = self.cached_credentials.get(profile) {
            return Ok(Some(credentials.clone()));
        }

        let credentials = self.read_credentials_file()?.remove(profile);
        if let Some(credentials) = &credentials {
            self.cached_credentials
                .insert(profile.to_owned(), credentials.clone());
        }
        Ok(credentials)
    }

    fn delete(&mut self, profile: &str) -> Result<bool> {
        self.cached_credentials.remove(profile);

        let mut credentials_by_profile = self.read_credentials_file()?;
        let removed = credentials_by_profile.remove(profile).is_some();
        if removed {
            self.write_credentials_file(credentials_by_profile)?;
        }
        Ok(removed)
    }

    fn write_credentials_file(
        &self,
        credentials_by_profile: BTreeMap<String, Credentials>,
    ) -> Result<()> {
        if credentials_by_profile.is_empty() {
            return self.remove_credentials_file();
        }

        let bytes = serde_json::to_vec_pretty(&credentials_by_profile)
            .context("serializing credentials")?;
        write_private(&self.file, &bytes)
            .with_context(|| format!("writing credential file {}", self.file.display()))
    }

    fn remove_credentials_file(&self) -> Result<()> {
        match fs::remove_file(&self.file) {
            Ok(()) => Ok(()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(err) => Err(err)
                .with_context(|| format!("deleting credential file {}", self.file.display())),
        }
    }

    fn read_credentials_file(&self) -> Result<BTreeMap<String, Credentials>> {
        let bytes = read_private(&self.file)
            .with_context(|| format!("reading credential file {}", self.file.display()))?;
        match bytes {
            Some(bytes) => serde_json::from_slice(&bytes)
                .with_context(|| format!("parsing credential file {}", self.file.display())),
            None => Ok(BTreeMap::new()),
        }
    }
}

fn config_path(settings: &Settings) -> Result<PathBuf> {
    let dir = match &settings.config_dir {
        Some(dir) => dir.clone(),
        None => dirs::config_dir()
            .map(|path| path.join(APP_NAME))
            .context("cannot locate the user config directory")?,
    };
    Ok(dir.join("config.toml"))
}

fn credentials_path(settings: &Settings) -> Result<PathBuf> {
    let dir = match &settings.data_dir {
        Some(dir) => dir.clone(),
        None => dirs::data_local_dir()
            .map(|path| path.join(APP_NAME))
            .context("cannot locate the local data directory")?,
    };
    Ok(dir.join("credentials.json"))
}

pub(crate) fn ensure_private_dir(dir: &Path) -> Result<()> {
    fs::create_dir_all(dir)
        .with_context(|| format!("creating config directory {}", dir.display()))?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(dir, fs::Permissions::from_mode(0o700))
            .with_context(|| format!("securing config directory {}", dir.display()))?;
    }
    Ok(())
}

/// The file's bytes, or `None` when there is no file. Never reads through a
/// symbolic link, and a file open to other users is made owner-only first.
#[allow(clippy::print_stderr)]
fn read_private(path: &Path) -> Result<Option<Vec<u8>>> {
    if fs::symlink_metadata(path).is_ok_and(|metadata| metadata.is_symlink()) {
        bail!("it is a symbolic link; remove the link and sign in again");
    }
    let mut file = match fs::File::open(path) {
        Ok(file) => file,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err.into()),
    };

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        let mode = file.metadata()?.permissions().mode() & 0o777;
        if mode & 0o077 != 0 {
            file.set_permissions(fs::Permissions::from_mode(0o600))
                .with_context(|| {
                    format!(
                        "it is open to other users (mode {mode:o}) and cannot be made owner-only"
                    )
                })?;
            eprintln!(
                "warning: {} was open to other users (mode {mode:o}) and is now owner-only; \
                 if anyone else uses this machine, run `rlmesh logout` and sign in again",
                path.display()
            );
        }
    }

    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    Ok(Some(bytes))
}

fn write_private(path: &Path, bytes: &[u8]) -> Result<()> {
    let dir = path.parent().context("file has no parent directory")?;
    ensure_private_dir(dir)?;

    let temporary = path.with_extension(format!("tmp-{}", std::process::id()));

    let mut options = fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);

    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }

    let mut file = options
        .open(&temporary)
        .with_context(|| format!("opening temporary file {}", temporary.display()))?;

    file.write_all(bytes)
        .with_context(|| format!("writing temporary file {}", temporary.display()))?;

    file.sync_all()
        .with_context(|| format!("syncing temporary file {}", temporary.display()))?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        file.set_permissions(fs::Permissions::from_mode(0o600))
            .with_context(|| format!("securing temporary file {}", temporary.display()))?;
    }

    drop(file);

    fs::rename(&temporary, path).with_context(|| format!("writing {}", path.display()))
}

#[cfg(test)]
mod tests;
