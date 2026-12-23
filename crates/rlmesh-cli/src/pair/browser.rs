//! `rlmesh pair HOST --browser`: pairs a browser token as a device of its
//! own, kept in `~/.config/rlmesh/browsers.toml` for this machine's
//! rlmesh-gateway, and prints the page URL with the token once.

use std::io::Write;

use anyhow::{Context, Result};
use rlmesh_session::auth::pairing::BROWSER;
use rlmesh_session::gateway::{BrowserToken, browsers_path, new_token};

const GATEWAY_PORT: u16 = 18080;

pub(super) async fn pair(host: &str, name: Option<&str>, stdout: &mut impl Write) -> Result<()> {
    let (_, paired) = super::pair_as(host, name.unwrap_or("browser"), BROWSER, stdout).await?;
    let token = new_token()?;
    let path = browsers_path().context("no home directory for ~/.config/rlmesh/browsers.toml")?;
    BrowserToken::new(&paired, &token).add(&path)?;
    writeln!(
        stdout,
        "paired a browser with {} as device {} ({}); this machine's rlmesh-gateway \
         serves it, its page opened as (shown once):\n\
         http://127.0.0.1:{GATEWAY_PORT}/#t={token}",
        paired.info.host_id,
        paired.info.device,
        path.display()
    )?;
    Ok(())
}
