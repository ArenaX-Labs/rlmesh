//! The key an embedded host's address carries (`…/{session}#{secret}.{host}`): what a
//! script, a sandbox or a board parses out of the address it was given, to attach as device
//! `local`.

use core::fmt;
use core::str::FromStr;

use zeroize::Zeroizing;

use super::{Credential, HostIdentity};
use crate::prelude::*;

/// The key an embedded host's address carries (`#{secret}.{host}`): its local secret, from
/// which a holder derives the `local` device's key, and its static public key.
#[derive(Clone, PartialEq, Eq)]
pub struct AddressKey {
    secret: Zeroizing<[u8; 32]>,
    host: [u8; 32],
    extensions: Vec<Extension>,
}

impl fmt::Debug for AddressKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("AddressKey(..)")
    }
}

const BASE32: &[u8; 32] = b"abcdefghijklmnopqrstuvwxyz234567";

/// `bytes` as unpadded lowercase base32 (52 characters).
pub fn base32(bytes: &[u8; 32]) -> String {
    let mut out = String::with_capacity(52);
    let (mut acc, mut bits) = (0_u32, 0_u32);
    for &b in bytes {
        acc = (acc << 8) | u32::from(b);
        bits += 8;
        while bits >= 5 {
            bits -= 5;
            out.push(char::from(BASE32[((acc >> bits) & 31) as usize]));
        }
    }
    if bits > 0 {
        out.push(char::from(BASE32[((acc << (5 - bits)) & 31) as usize]));
    }
    out
}

/// The 32 bytes of unpadded base32 `text` (either case), if it is exactly that.
pub fn unbase32(text: &str) -> Option<[u8; 32]> {
    if text.len() != 52 {
        return None;
    }
    let mut out = [0_u8; 32];
    let (mut acc, mut bits, mut at) = (0_u32, 0_u32, 0);
    for c in text.bytes() {
        let value = BASE32.iter().position(|&b| b == c.to_ascii_lowercase())?;
        acc = (acc << 5) | u32::try_from(value).ok()?;
        bits += 5;
        if bits >= 8 {
            bits -= 8;
            *out.get_mut(at)? = (acc >> bits) as u8;
            at += 1;
        }
    }
    (at == 32 && acc & ((1 << bits) - 1) == 0).then_some(out)
}

/// An address key that isn't `{secret}.{host key}` with canonical extensions, or one carrying a
/// critical extension this build does not know.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AddressKeyError {
    /// Not `{secret}.{host key}`: two 52-character base32 parts.
    #[error("not {{secret}}.{{host key}}")]
    Malformed,
    /// The secret or host key in a spelling other than the one printed: lowercase unpadded
    /// base32 is the only spelling of an address key.
    #[error("not as printed: an address key is lowercase; use the address exactly as printed")]
    NotAsPrinted,
    /// An extension field that breaks the grammar: its reason, never its value.
    #[error("extension field {field} is not canonical: {why}")]
    Extension {
        /// The field's position, from 1.
        field: usize,
        /// What is wrong with it.
        why: &'static str,
    },
    /// More extension fields, or a longer key, than the grammar allows.
    #[error("the key is over its bounds: {0}")]
    TooLong(&'static str),
    /// A critical extension this build does not know: the address needs a newer build.
    #[error(
        "the address requires extension {tag:?}, which this build does not know; use a newer build"
    )]
    UnknownCritical {
        /// The extension's tag.
        tag: String,
    },
}

/// The most extension fields an address key carries.
pub const MAX_EXTENSIONS: usize = 8;
/// The longest extension value, in base32 characters (160 bytes).
pub const MAX_EXTENSION_VALUE: usize = 256;
/// The longest address key, `{secret}.{host}` and its extensions, in characters.
pub const MAX_KEY_TEXT: usize = 1024;
/// The length of an extension's tag, in characters.
pub const TAG_LEN: usize = 2;

/// Extension tags this build understands. None is defined yet: every critical extension is
/// refused and every non-critical one is kept and ignored.
const KNOWN_TAGS: &[&str] = &[];

/// One extension field of an address key: `.{marker}{tag}{value}`, where the marker is `c`
/// (critical: a build that does not know the tag refuses the address) or `n` (non-critical: it
/// is ignored), the tag is two characters of `a-z2-7`, and the value is the lowercase unpadded
/// base32 of up to 160 bytes.
#[derive(Clone, PartialEq, Eq)]
pub struct Extension {
    critical: bool,
    tag: [u8; TAG_LEN],
    value: Zeroizing<String>,
}

impl fmt::Debug for Extension {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Extension")
            .field("critical", &self.critical)
            .field("tag", &self.tag())
            .finish_non_exhaustive()
    }
}

impl Extension {
    /// Whether a build that does not know its tag must refuse the address.
    pub fn critical(&self) -> bool {
        self.critical
    }

    /// Its tag.
    pub fn tag(&self) -> &str {
        core::str::from_utf8(&self.tag).unwrap_or_default()
    }

    /// Its value's bytes.
    pub fn value(&self) -> Zeroizing<Vec<u8>> {
        Zeroizing::new(decode_value(&self.value).unwrap_or_default())
    }

    fn parse(field: usize, text: &str) -> Result<Self, AddressKeyError> {
        let bad = |why| AddressKeyError::Extension { field, why };
        let bytes = text.as_bytes();
        let critical = match bytes.first() {
            Some(b'c') => true,
            Some(b'n') => false,
            _ => {
                return Err(bad(
                    "its marker is neither c (critical) nor n (non-critical)",
                ));
            }
        };
        let tag: [u8; TAG_LEN] = bytes
            .get(1..=TAG_LEN)
            .and_then(|t| t.try_into().ok())
            .filter(|t: &[u8; TAG_LEN]| t.iter().all(|b| BASE32.contains(b)))
            .ok_or_else(|| bad("its tag is not two characters of a-z2-7"))?;
        let value = &text[1 + TAG_LEN..];
        if value.len() > MAX_EXTENSION_VALUE {
            return Err(bad("its value is over 256 characters"));
        }
        decode_value(value)
            .filter(|decoded| encode_value(decoded) == value)
            .ok_or_else(|| bad("its value is not lowercase unpadded base32"))?;
        Ok(Self {
            critical,
            tag,
            value: Zeroizing::new(value.into()),
        })
    }
}

fn encode_value(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(5) * 8);
    let (mut acc, mut bits) = (0_u32, 0_u32);
    for &b in bytes {
        acc = (acc << 8) | u32::from(b);
        bits += 8;
        while bits >= 5 {
            bits -= 5;
            out.push(char::from(BASE32[((acc >> bits) & 31) as usize]));
        }
    }
    if bits > 0 {
        out.push(char::from(BASE32[((acc << (5 - bits)) & 31) as usize]));
    }
    out
}

fn decode_value(text: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() * 5 / 8);
    let (mut acc, mut bits) = (0_u32, 0_u32);
    for c in text.bytes() {
        let value = BASE32.iter().position(|&b| b == c)?;
        acc = ((acc << 5) | u32::try_from(value).ok()?) & 0xffff;
        bits += 5;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    (acc & ((1 << bits) - 1) == 0).then_some(out)
}

/// The 32 bytes of one base32 part of an address key, only in the spelling [`base32`] prints.
fn canonical(text: &str) -> Result<[u8; 32], AddressKeyError> {
    let bytes = unbase32(text).ok_or(AddressKeyError::Malformed)?;
    if text.bytes().any(|b| b.is_ascii_uppercase()) {
        return Err(AddressKeyError::NotAsPrinted);
    }
    Ok(bytes)
}

fn extensions(rest: &str) -> Result<Vec<Extension>, AddressKeyError> {
    let mut out: Vec<Extension> = Vec::new();
    for (at, text) in rest.split('.').enumerate() {
        let field = at + 1;
        if field > MAX_EXTENSIONS {
            return Err(AddressKeyError::TooLong("more than 8 extension fields"));
        }
        let extension = Extension::parse(field, text)?;
        if out.last().is_some_and(|last| last.tag >= extension.tag) {
            return Err(AddressKeyError::Extension {
                field,
                why: "tags must be distinct and in ascending order",
            });
        }
        out.push(extension);
    }
    if let Some(unknown) = out
        .iter()
        .find(|e| e.critical && !KNOWN_TAGS.contains(&e.tag()))
    {
        return Err(AddressKeyError::UnknownCritical {
            tag: unknown.tag().into(),
        });
    }
    Ok(out)
}

impl AddressKey {
    /// The key of `identity`'s address.
    pub fn of(identity: &HostIdentity) -> Self {
        Self {
            secret: Zeroizing::new(*identity.local_secret()),
            host: *identity.static_public(),
            extensions: Vec::new(),
        }
    }

    /// The local secret, from which a holder derives the `local` device's key: a credential,
    /// never to be shown.
    pub fn local_secret(&self) -> &[u8; 32] {
        &self.secret
    }

    /// Whether `other` names the same credential (secret and host key), whatever extensions
    /// either carries: what reaching a server depends on, as against [`PartialEq`], which also
    /// compares their extensions' text.
    pub fn same_credential(&self, other: &AddressKey) -> bool {
        self.secret == other.secret && self.host == other.host
    }

    /// What identifies the server this key reaches, with nothing secret in it: the host's
    /// static key and the public key of the `local` device the secret derives. Ignored
    /// extensions take no part.
    pub fn identity(&self) -> ([u8; 32], [u8; 32]) {
        (self.host, *self.credential().device_public())
    }

    /// Its extension fields, in tag order: none a build refuses, each critical one known.
    pub fn extensions(&self) -> &[Extension] {
        &self.extensions
    }

    /// The credential of its holder (device `local`).
    pub fn credential(&self) -> Credential {
        Credential::local(&self.secret, self.host)
    }

    /// The password of the host's gated links ([`link_password`]).
    pub fn link_password(&self) -> Zeroizing<String> {
        link_password(&self.secret)
    }
}

/// The `kdf` label of an embedded host's link password.
pub const LINK_LABEL: &[u8] = b"rlmesh/v2 link";

/// The Zenoh `usrpwd` password of an embedded host's links: `kdf(local secret, "rlmesh/v2
/// link")`, base32. Only holders of the address's key (and the host) have it, so no one
/// else links to the router of a loopback or launched host.
pub fn link_password(secret: &[u8; 32]) -> Zeroizing<String> {
    let key = Zeroizing::new(
        crate::crypto::lp::kdf(secret, LINK_LABEL, &[])
            .unwrap_or_else(|_| unreachable!("a short label")),
    );
    Zeroizing::new(base32(&key))
}

impl FromStr for AddressKey {
    type Err = AddressKeyError;

    /// Reads `{secret}.{host key}[.{extension}]…`; see [`Extension`] for a field's grammar. The
    /// secret and the host key are each the 52 characters [`base32`] prints: lowercase, unpadded,
    /// with the last character's spare bits zero. Any other spelling, uppercase included, is
    /// refused, so an address key has exactly one text.
    /// Fields are at most [`MAX_EXTENSIONS`], their tags distinct and ascending, and the whole
    /// key at most [`MAX_KEY_TEXT`] characters. An unknown non-critical field is kept (so the
    /// key displays and compares as written) and ignored; an unknown critical one is refused.
    fn from_str(text: &str) -> Result<Self, AddressKeyError> {
        let text = text.trim();
        if text.len() > MAX_KEY_TEXT {
            return Err(AddressKeyError::TooLong("over 1024 characters"));
        }
        let (secret, rest) = text.split_once('.').ok_or(AddressKeyError::Malformed)?;
        let (host, rest) = rest
            .split_once('.')
            .map_or((rest, None), |(host, rest)| (host, Some(rest)));
        Ok(Self {
            secret: Zeroizing::new(canonical(secret)?),
            host: canonical(host)?,
            extensions: rest.map(extensions).transpose()?.unwrap_or_default(),
        })
    }
}

impl fmt::Display for AddressKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", base32(&self.secret), base32(&self.host))?;
        for extension in &self.extensions {
            let marker = if extension.critical { 'c' } else { 'n' };
            write!(f, ".{marker}{}{}", extension.tag(), *extension.value)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
