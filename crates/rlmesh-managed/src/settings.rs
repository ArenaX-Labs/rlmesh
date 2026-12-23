//! Process-level settings the CLI and [`Client`](super::Client) read once:
//! where the profile files live, and an API key and its platform that bypass
//! profiles.

use super::Error;
use super::http::normalize_base_url;

use std::fmt;
use std::path::PathBuf;

/// Where the profile store lives and which credential bypasses it, read from
/// the `RLMESH_*` environment by [`Settings::from_env`].
#[derive(Clone, Default)]
pub struct Settings {
    /// Overrides the config directory (`RLMESH_CONFIG_DIR`).
    pub config_dir: Option<PathBuf>,
    /// Overrides the data directory holding credentials (`RLMESH_DATA_DIR`).
    pub data_dir: Option<PathBuf>,
    /// A platform API key (`RLMESH_API_KEY`); `token`, `eval`, and `whoami`
    /// use it instead of a signed-in profile.
    pub api_key: Option<String>,
    /// The platform the API key belongs to (`RLMESH_PLATFORM_URL`).
    pub platform_url: Option<String>,
}

impl fmt::Debug for Settings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Settings")
            .field("config_dir", &self.config_dir)
            .field("data_dir", &self.data_dir)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("platform_url", &self.platform_url)
            .finish()
    }
}

impl Settings {
    /// Reads `RLMESH_CONFIG_DIR`, `RLMESH_DATA_DIR`, `RLMESH_API_KEY` and
    /// `RLMESH_PLATFORM_URL`; blank values are unset.
    ///
    /// # Errors
    /// Naming a key or URL variable that is not valid Unicode, never its value.
    pub fn from_env() -> Result<Self, Error> {
        let var = |name: &str| match std::env::var(name) {
            Ok(text) => Ok(Some(text.trim().to_owned()).filter(|text| !text.is_empty())),
            Err(std::env::VarError::NotPresent) => Ok(None),
            Err(std::env::VarError::NotUnicode(_)) => {
                Err(Error(anyhow::anyhow!("{name} is not valid Unicode")))
            }
        };
        let dir = |name: &str| match std::env::var_os(name)?.into_string() {
            Ok(text) => Some(text.trim().to_owned())
                .filter(|text| !text.is_empty())
                .map(PathBuf::from),
            Err(raw) => Some(PathBuf::from(raw)),
        };
        Ok(Self {
            config_dir: dir("RLMESH_CONFIG_DIR"),
            data_dir: dir("RLMESH_DATA_DIR"),
            api_key: var("RLMESH_API_KEY")?,
            platform_url: var("RLMESH_PLATFORM_URL")?
                .map(|value| normalize_base_url(&value))
                .filter(|value| !value.is_empty()),
        })
    }

    /// Settings confined to the given directories, for a test harness or a
    /// sandboxed CI job.
    pub fn isolated(config_dir: impl Into<PathBuf>, data_dir: impl Into<PathBuf>) -> Self {
        Self {
            config_dir: Some(config_dir.into()),
            data_dir: Some(data_dir.into()),
            ..Self::default()
        }
    }

    /// The same settings with `api_key` (and its platform) set.
    pub fn with_api_key(mut self, api_key: &str, platform_url: Option<&str>) -> Self {
        self.api_key = Some(api_key.to_owned());
        self.platform_url = platform_url.map(normalize_base_url);
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    #[allow(unsafe_code)]
    fn a_key_or_url_that_is_not_unicode_is_refused_by_name_and_a_directory_is_kept() {
        use std::os::unix::ffi::OsStrExt;
        let bytes = std::ffi::OsStr::from_bytes(b"/secret\xff");
        // SAFETY: nextest runs each test in a process of its own.
        unsafe { std::env::set_var("RLMESH_DATA_DIR", bytes) };
        let settings = Settings::from_env().unwrap();
        assert_eq!(settings.data_dir, Some(PathBuf::from(bytes)));
        for var in ["RLMESH_API_KEY", "RLMESH_PLATFORM_URL"] {
            // SAFETY: as above.
            unsafe { std::env::set_var(var, bytes) };
            let err = Settings::from_env().unwrap_err();
            assert_eq!(err.to_string(), format!("{var} is not valid Unicode"));
            assert!(!format!("{err:?}").contains("secret"));
            // SAFETY: as above.
            unsafe { std::env::remove_var(var) };
        }
    }

    #[test]
    fn isolated_settings_take_their_directories_and_an_api_key() {
        let settings =
            Settings::isolated("/tmp/c", "/tmp/d").with_api_key(" key ", Some("api.example.com/"));
        assert_eq!(
            settings.config_dir.as_deref(),
            Some(std::path::Path::new("/tmp/c"))
        );
        assert_eq!(settings.api_key.as_deref(), Some(" key "));
        assert_eq!(
            settings.platform_url.as_deref(),
            Some("https://api.example.com")
        );
    }
}
