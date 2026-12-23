//! The host accepts traffic only from the generation in effect: a handshake makes a candidate,
//! which takes effect when the host accepts its sealed `Attach`.

use zeroize::Zeroizing;

pub mod address;
mod credential;
mod host;
pub mod issuer;
pub mod keyring;
mod link;
pub mod pairing;
mod window;

pub use address::AddressKey;
pub use credential::{Attached, AuthError, Credential, finish};
pub use host::{Candidate, Device, HostAuth, HostIdentity, Pin};
pub use issuer::KeyIssuer;
pub use keyring::{KeyError, Keyring, StreamWindows};
pub use link::{Link, LinkError, ReplyOutcome, open_health, open_state, open_view};
pub use window::{Admit, REQUEST_WINDOW, RequestWindow};

#[cfg(doc)]
use crate::crypto::Rng;
use crate::crypto::StaticKeypair;
use crate::crypto::lp::kdf;

/// The device of every process holding an embedded host's address.
pub const LOCAL_DEVICE: &str = "local";
pub const LOCAL_LABEL: &[u8] = b"rlmesh/v2 local x25519";
pub const HOST_ID_LABEL: &[u8] = b"rlmesh/v2 host id";

fn local_keypair(secret: &[u8; 32]) -> StaticKeypair {
    let mut private = Zeroizing::new(
        kdf(secret, LOCAL_LABEL, &[]).unwrap_or_else(|_| unreachable!("a short label")),
    );
    StaticKeypair::from_private(&mut private)
}

#[cfg(test)]
mod tests;
