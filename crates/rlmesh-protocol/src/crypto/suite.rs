//! The pair channel's crypto suites: what one connection's handshake and envelope run, chosen
//! per connection from both sides' allow-lists.
//!
//! A suite fixes the Noise pattern, the key exchange (and KEM, if any), the AEAD of the
//! handshake and of the envelope, the integrity-only MAC, the Noise hash and the exact length of
//! the handshake's first message. It never fixes the credential derivations (the device key, the
//! link password, the host id).
//!
//! | Id | Suite | Status |
//! |---|---|---|
//! | 0 | none | invalid: an unset suite is refused, never read as classical |
//! | 1 | `Noise_IK_25519_ChaChaPoly_BLAKE2s` (`classical`) | built everywhere; mandatory |
//! | 2 | hybrid X25519 + ML-KEM-768 | reserved for the final hybrid suite |
//! | 3 | pre-shared key from the address secret | reserved |
//! | 4 | CNSA-shaped (ML-KEM-1024, AES-256-GCM, SHA-384/512) | reserved |
//! | 5 to 65,535 | post-quantum authentication and later stable suites | reserved |
//! | from `0x8000_0000` | experimental suites, never frozen | see [`HYBRID_EXPERIMENTAL_ID`] |
//!
//! Ids are never reused. The best suite of a set is the one with the highest [`Suite::rank`],
//! a fixed table that no configuration or message order changes. A reserved or unknown id is
//! never offered, accepted, ranked or aliased to a known suite.

use core::fmt;

use super::sealed::Envelope;
use crate::prelude::*;

/// The id of the classical suite, `Noise_IK_25519_ChaChaPoly_BLAKE2s`.
pub const CLASSICAL_ID: u32 = 1;
/// The id of the experimental hybrid suite (X25519 and ML-KEM-768 under Noise's `hfs`
/// modifier), outside the stable range and never frozen.
pub const HYBRID_EXPERIMENTAL_ID: u32 = 0x8000_0001;
/// Ids held for suites not built: 2 (the final hybrid), 3 (a pre-shared key from the address
/// secret), 4 (CNSA-shaped); 5 and up are held for post-quantum authentication.
pub const RESERVED: [u32; 3] = [2, 3, 4];
const HYBRID_EXPERIMENTAL_NAME: &str = "x25519-mlkem768-hfs-experimental";
const HYBRID_EXPERIMENTAL_NOISE: &str = "Noise_IKhfs_25519+MLKEM768_ChaChaPoly_BLAKE2s";
/// The most suites one offer or allow-list holds.
pub const MAX_SUITES: usize = 8;
/// The environment variable naming a side's allowed suites when its options name none:
/// comma-separated suite names (unset: [`Suites::default`]).
pub const SUITES_VAR: &str = "RLMESH_PAIR_SUITES";

/// Whether a suite is settled or only built to be measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stability {
    /// Frozen with its wire.
    Stable,
    /// Never in a default list, refused unless named explicitly, and free to change.
    Experimental,
}

/// A suite this build implements.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Suite {
    /// `Noise_IK_25519_ChaChaPoly_BLAKE2s`, ChaCha20-Poly1305 envelopes and Poly1305
    /// integrity tags.
    Classical,
    /// `Noise_IKhfs_25519+MLKEM768_ChaChaPoly_BLAKE2s`: the classical suite with an ML-KEM-768
    /// encapsulation mixed into the key schedule, so a recording stays confidential unless both
    /// X25519 and ML-KEM-768 are broken. Authentication stays X25519. Experimental and never
    /// frozen; its ML-KEM implementation (RustCrypto `ml-kem`) is not independently audited, and
    /// `snow` 0.10 leaves its stack copies of the shared secret unwiped.
    #[cfg(feature = "x25519-mlkem768-experimental")]
    HybridMlKem768Experimental,
}

impl Suite {
    /// Every suite this build implements, in id order.
    pub const BUILT: &'static [Suite] = &[
        Suite::Classical,
        #[cfg(feature = "x25519-mlkem768-experimental")]
        Suite::HybridMlKem768Experimental,
    ];

    /// Its wire id.
    pub const fn id(self) -> u32 {
        match self {
            Self::Classical => CLASSICAL_ID,
            #[cfg(feature = "x25519-mlkem768-experimental")]
            Self::HybridMlKem768Experimental => HYBRID_EXPERIMENTAL_ID,
        }
    }

    /// The suite of wire id `id`, if this build implements it.
    pub fn from_id(id: u32) -> Option<Self> {
        Self::BUILT.iter().copied().find(|suite| suite.id() == id)
    }

    /// The name an operator writes: `classical` or `x25519-mlkem768-hfs-experimental`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Classical => "classical",
            #[cfg(feature = "x25519-mlkem768-experimental")]
            Self::HybridMlKem768Experimental => HYBRID_EXPERIMENTAL_NAME,
        }
    }

    /// Its Noise protocol name, hashed into the handshake.
    pub const fn noise(self) -> &'static str {
        match self {
            Self::Classical => "Noise_IK_25519_ChaChaPoly_BLAKE2s",
            #[cfg(feature = "x25519-mlkem768-experimental")]
            Self::HybridMlKem768Experimental => HYBRID_EXPERIMENTAL_NOISE,
        }
    }

    /// Its place in the fixed preference order: of two suites both sides allow, the higher
    /// rank wins.
    pub const fn rank(self) -> u16 {
        match self {
            Self::Classical => 10,
            #[cfg(feature = "x25519-mlkem768-experimental")]
            Self::HybridMlKem768Experimental => 20,
        }
    }

    /// Whether it is frozen or experimental.
    pub const fn stability(self) -> Stability {
        match self {
            Self::Classical => Stability::Stable,
            #[cfg(feature = "x25519-mlkem768-experimental")]
            Self::HybridMlKem768Experimental => Stability::Experimental,
        }
    }

    /// Whether its key exchange resists a quantum attacker who records the traffic now and
    /// decrypts it later. No suite here authenticates against a quantum attacker.
    pub const fn post_quantum(self) -> bool {
        match self {
            Self::Classical => false,
            #[cfg(feature = "x25519-mlkem768-experimental")]
            Self::HybridMlKem768Experimental => true,
        }
    }

    /// The exact length of its handshake's first message (an empty payload).
    pub const fn msg1_len(self) -> usize {
        match self {
            Self::Classical => 32 + 48 + 16,
            #[cfg(feature = "x25519-mlkem768-experimental")]
            Self::HybridMlKem768Experimental => 32 + (1184 + 16) + 48 + 16,
        }
    }

    /// Its handshake's second message's length over its payload.
    pub const fn msg2_overhead(self) -> usize {
        match self {
            Self::Classical => 32 + 16,
            #[cfg(feature = "x25519-mlkem768-experimental")]
            Self::HybridMlKem768Experimental => 32 + (1088 + 16) + 16,
        }
    }

    /// The AEAD and integrity-only MAC of its envelopes.
    pub const fn envelope(self) -> Envelope {
        match self {
            Self::Classical => Envelope::ChaCha20Poly1305,
            #[cfg(feature = "x25519-mlkem768-experimental")]
            Self::HybridMlKem768Experimental => Envelope::ChaCha20Poly1305,
        }
    }

    /// The suite named `text`: its [`name`](Self::name) or its [`noise`](Self::noise) name,
    /// any case.
    ///
    /// # Errors
    /// [`SuiteError::NotBuilt`] for the experimental suite in a build without its feature,
    /// [`SuiteError::Unknown`] for any other name no built suite has.
    pub fn parse(text: &str) -> Result<Self, SuiteError> {
        let text = text.trim();
        let named = |name: &str, noise: &str| {
            name.eq_ignore_ascii_case(text) || noise.eq_ignore_ascii_case(text)
        };
        if let Some(suite) = Self::BUILT
            .iter()
            .copied()
            .find(|s| named(s.name(), s.noise()))
        {
            return Ok(suite);
        }
        if named(HYBRID_EXPERIMENTAL_NAME, HYBRID_EXPERIMENTAL_NOISE) {
            return Err(SuiteError::NotBuilt(HYBRID_EXPERIMENTAL_NAME));
        }
        Err(SuiteError::Unknown(text.to_string()))
    }
}

impl fmt::Display for Suite {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// A suite list that cannot be used.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SuiteError {
    /// A name no suite in this build has.
    #[error("unknown pair suite {0:?}; this build has {built}", built = built_names())]
    Unknown(String),
    /// The experimental suite, named in a build without the `x25519-mlkem768-experimental`
    /// feature.
    #[error(
        "pair suite {0:?} is not in this build: it needs the Rust feature \
         x25519-mlkem768-experimental, which no prebuilt package (the Python wheel included) \
         enables; this build has {built}",
        built = built_names()
    )]
    NotBuilt(&'static str),
    /// No suite at all.
    #[error("no pair suite allowed; this build has {built}", built = built_names())]
    Empty,
    /// More than [`MAX_SUITES`].
    #[error("{0} pair suites allowed; at most {MAX_SUITES}")]
    TooMany(usize),
}

fn built_names() -> String {
    names(Suite::BUILT.iter().copied())
}

fn names(suites: impl Iterator<Item = Suite>) -> String {
    suites.map(Suite::name).collect::<Vec<_>>().join(", ")
}

/// One side's allow-list: a set of built suites, in id order, never empty.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Suites(Vec<Suite>);

impl Default for Suites {
    /// The provisional default: classical only.
    fn default() -> Self {
        Self(vec![Suite::Classical])
    }
}

impl Suites {
    /// The set of `suites`, duplicates dropped.
    ///
    /// # Errors
    /// [`SuiteError::Empty`] for none, [`SuiteError::TooMany`] past [`MAX_SUITES`].
    pub fn new(suites: impl IntoIterator<Item = Suite>) -> Result<Self, SuiteError> {
        let mut list: Vec<Suite> = suites.into_iter().collect();
        list.sort_by_key(|s| s.id());
        list.dedup();
        match list.len() {
            0 => Err(SuiteError::Empty),
            n if n > MAX_SUITES => Err(SuiteError::TooMany(n)),
            _ => Ok(Self(list)),
        }
    }

    /// The set of comma-separated suite names, any case (`classical`,
    /// `x25519-mlkem768-hfs-experimental`); an experimental suite is allowed only so.
    ///
    /// # Errors
    /// [`SuiteError`] for an unknown name or an empty or oversized list.
    pub fn parse(text: &str) -> Result<Self, SuiteError> {
        Self::new(
            text.split(',')
                .filter(|name| !name.trim().is_empty())
                .map(Suite::parse)
                .collect::<Result<Vec<_>, _>>()?,
        )
    }

    /// Its suites, in id order.
    pub fn suites(&self) -> &[Suite] {
        &self.0
    }

    /// Its wire ids, ascending: the canonical form an offer and an accept carry.
    pub fn ids(&self) -> Vec<u32> {
        self.0.iter().map(|s| s.id()).collect()
    }

    /// Whether it allows `suite`.
    pub fn contains(&self, suite: Suite) -> bool {
        self.0.contains(&suite)
    }

    /// Its best suite by rank.
    pub fn best(&self) -> Suite {
        best(self.0.iter().copied()).unwrap_or(Suite::Classical)
    }

    /// Whether every suite in it is post-quantum: it requires a post-quantum key exchange.
    pub fn requires_post_quantum(&self) -> bool {
        self.0.iter().all(|s| s.post_quantum())
    }

    /// Its suites' names, comma-separated.
    pub fn names(&self) -> String {
        names(self.0.iter().copied())
    }
}

impl fmt::Display for Suites {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}]", self.names())
    }
}

fn best(suites: impl Iterator<Item = Suite>) -> Option<Suite> {
    suites.max_by_key(|s| s.rank())
}

/// The best suite by rank among the ids of `offer` that `allowed` contains: ids this build does
/// not know are ignored, never ranked.
pub fn best_common(offer: &[u32], allowed: &Suites) -> Option<Suite> {
    best(
        offer
            .iter()
            .filter_map(|id| Suite::from_id(*id))
            .filter(|s| allowed.contains(*s)),
    )
}

/// Why an offer is not canonical.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum OfferError {
    /// No suite was chosen.
    #[error("the handshake names no suite")]
    Unset,
    /// No suite was offered.
    #[error("the handshake offers no suite")]
    Empty,
    /// More than [`MAX_SUITES`] offered.
    #[error("the handshake offers {0} suites; at most {MAX_SUITES}")]
    TooMany(usize),
    /// Id 0 offered, or ids out of ascending order or repeated.
    #[error("the offered suites {0:?} are not ascending, distinct and nonzero")]
    NotCanonical(Vec<u32>),
    /// The chosen suite is not among the offered.
    #[error("the chosen suite {chosen} is not among the offered {offer:?}")]
    NotOffered {
        /// The chosen suite.
        chosen: u32,
        /// The offer.
        offer: Vec<u32>,
    },
}

/// Checks that `offer` is canonical (1 to [`MAX_SUITES`] ids, ascending, distinct, nonzero)
/// and holds `chosen`, which is set. Unknown ids pass: they are bound into the transcript and
/// ignored when choosing.
///
/// # Errors
/// [`OfferError`].
pub fn check_offer(chosen: u32, offer: &[u32]) -> Result<(), OfferError> {
    if chosen == 0 {
        return Err(OfferError::Unset);
    }
    if offer.is_empty() {
        return Err(OfferError::Empty);
    }
    if offer.len() > MAX_SUITES {
        return Err(OfferError::TooMany(offer.len()));
    }
    if offer[0] == 0 || offer.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(OfferError::NotCanonical(offer.to_vec()));
    }
    if !offer.contains(&chosen) {
        return Err(OfferError::NotOffered {
            chosen,
            offer: offer.to_vec(),
        });
    }
    Ok(())
}

/// Names a list of wire ids, each by its suite's name where this build knows it.
pub fn describe_ids(ids: &[u32]) -> String {
    let named: Vec<String> = ids
        .iter()
        .map(|id| Suite::from_id(*id).map_or_else(|| format!("suite {id}"), |s| s.name().into()))
        .collect();
    format!("[{}]", named.join(", "))
}

/// Whether an allow-list and a payload level may run together: a list that requires a
/// post-quantum key exchange protects nothing it does not encrypt, so with integrity-only
/// payloads it needs `allow_integrity`.
///
/// # Errors
/// The reason, for an operator.
pub fn check_policy(suites: &Suites, encrypted: bool, allow_integrity: bool) -> Result<(), String> {
    if suites.requires_post_quantum() && !encrypted && !allow_integrity {
        return Err(format!(
            "the pair suites {suites} require a post-quantum key exchange, which protects only \
             what is encrypted, but payloads are integrity-only: set payload protection to \
             encrypted, or allow integrity-only payloads with post-quantum suites explicitly"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
