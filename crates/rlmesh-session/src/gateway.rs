//! The RLMesh browser gateway: browsers join a real-time session (protocol
//! v2) over WebSockets, one per traffic class, because a page cannot open
//! the session's own transport (no raw TCP or UDP).
//!
//! The gateway is a session participant, not a second authority: every browser
//! control connection attaches a participant of its own ([`bridge`]); leases,
//! releases and the session verbs go to the host through it, the browser's
//! heartbeats and chunks are forwarded as sent, and samples and authority
//! updates reach the browser as their publisher sent them ([`frame`]). The
//! browser side ([`server`]) sits behind [`security`]: a loopback bind by
//! default, a bearer token in the subprotocol list, an Origin allowlist and
//! per-connection limits, and optional TLS ([`tls`]). `javascript/docs/browser.md`
//! describes the binding and the security model.

pub mod bridge;
pub mod config;
pub mod frame;
pub mod security;
pub mod server;
pub mod tls;
mod tokens;

pub use bridge::{BrowserLink, Gateway, Outbound};
pub use config::{ADDRESS_VAR, Args, Config};
pub use server::{AppState, router};
pub use tokens::{BrowserToken, browsers_path, new_token, token_hash};
