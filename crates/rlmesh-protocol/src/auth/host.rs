use super::credential::Credential;
use super::{HOST_ID_LABEL, KeyIssuer, LOCAL_DEVICE, address, local_keypair};
use crate::authority::Access;
use crate::crypto::StaticKeypair;
use crate::crypto::handshake::{self, IkResponder};
use crate::crypto::lp::hash_labelled;
use crate::crypto::{Rng, RngError, SealReceiver, SealSender, SignedSender};
use crate::prelude::*;
use crate::wire::{
    CtlError, CtlStatus, DatagramOffer, HandshakeAccept, HandshakeRequest, ParticipantId,
};
use crate::wire::{codec, version};
use alloc::collections::BTreeMap;
use zeroize::{Zeroize, Zeroizing};

pub struct HostIdentity {
    pub(super) noise: StaticKeypair,
    sign: Zeroizing<[u8; 32]>,
    sign_public: [u8; 32],
    local: Zeroizing<[u8; 32]>,
}

impl core::fmt::Debug for HostIdentity {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HostIdentity")
            .field("static", self.noise.public())
            .finish_non_exhaustive()
    }
}

impl HostIdentity {
    pub fn generate(rng: &mut dyn Rng) -> Result<Self, RngError> {
        let noise = StaticKeypair::generate(rng)?;
        let mut sign = Zeroizing::new([0u8; 32]);
        rng.fill_bytes(&mut sign[..])?;
        let mut local = Zeroizing::new([0u8; 32]);
        rng.fill_bytes(&mut local[..])?;
        let sign_public = SignedSender::new(&sign, 0).verifying_key();
        Ok(Self {
            noise,
            sign,
            sign_public,
            local,
        })
    }

    /// The secrets are wiped in place.
    pub fn from_secrets(noise: &mut [u8; 32], sign: &mut [u8; 32], local: &mut [u8; 32]) -> Self {
        let noise = StaticKeypair::from_private(noise);
        let sign_bytes = Zeroizing::new(*sign);
        let local_bytes = Zeroizing::new(*local);
        sign.zeroize();
        local.zeroize();
        let sign_public = SignedSender::new(&sign_bytes, 0).verifying_key();
        Self {
            noise,
            sign: sign_bytes,
            sign_public,
            local: local_bytes,
        }
    }

    pub fn static_public(&self) -> &[u8; 32] {
        self.noise.public()
    }

    pub fn static_keypair(&self) -> &StaticKeypair {
        &self.noise
    }

    /// `rlm-` and 6 hex digits of `BLAKE2s(lp("rlmesh/v2 host id") ‖ static key ‖ signing key)`.
    pub fn host_id(&self) -> String {
        let digest = hash_labelled(HOST_ID_LABEL, &[self.noise.public(), &self.sign_public])
            .unwrap_or_else(|_| unreachable!("a short label"));
        format!("rlm-{:02x}{:02x}{:02x}", digest[0], digest[1], digest[2])
    }

    pub fn local_secret(&self) -> &[u8; 32] {
        &self.local
    }

    /// Wiping the copies is the caller's job.
    pub fn write_secrets(&self, noise: &mut [u8; 32], sign: &mut [u8; 32]) {
        self.noise.write_private(noise);
        sign.copy_from_slice(&self.sign[..]);
    }

    pub fn link_password(&self) -> Zeroizing<String> {
        address::link_password(&self.local)
    }

    pub fn local_public(&self) -> [u8; 32] {
        *local_keypair(&self.local).public()
    }

    pub fn local_credential(&self) -> Credential {
        Credential::local(&self.local, *self.noise.public())
    }

    pub fn signer(&self, host_instance: u64) -> SignedSender {
        SignedSender::new(&self.sign, host_instance)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Device {
    pub id: String,
    pub public: [u8; 32],
    pub access: crate::authority::DeviceAccess,
}

/// In effect only once the host accepts its sealed `Attach`.
#[derive(Debug)]
pub struct Candidate {
    pub participant: ParticipantId,
    pub device: String,
    pub generation: u32,
    pub up_key_id: u32,
    pub up: SealReceiver,
    pub down: SealSender,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pin {
    /// Checked at every handshake.
    pub device: String,
}

#[derive(Debug)]
pub struct HostAuth {
    tenant: String,
    session: String,
    host_instance: u64,
    sign_public: [u8; 32],
    devices: BTreeMap<[u8; 32], String>,
    names: BTreeMap<ParticipantId, String>,
    pins: BTreeMap<ParticipantId, Pin>,
    current: BTreeMap<ParticipantId, u32>,
    last_generation: u32,
    issuer: KeyIssuer,
    datagram: Option<DatagramOffer>,
}

fn refused(status: CtlStatus, message: impl core::fmt::Display) -> CtlError {
    CtlError::new(status, message)
}

impl HostAuth {
    pub fn new(identity: &HostIdentity, tenant: &str, session: &str, host_instance: u64) -> Self {
        let mut table = BTreeMap::new();
        table.insert(identity.local_public(), LOCAL_DEVICE.to_string());
        Self {
            tenant: tenant.to_string(),
            session: session.to_string(),
            host_instance,
            sign_public: identity.sign_public,
            devices: table,
            names: BTreeMap::new(),
            pins: BTreeMap::new(),
            current: BTreeMap::new(),
            last_generation: 0,
            issuer: KeyIssuer::default(),
            datagram: None,
        }
    }

    pub fn offer_datagram(&mut self, datagram: Option<DatagramOffer>) {
        self.datagram = datagram;
    }

    pub fn issuer(&mut self) -> &mut KeyIssuer {
        &mut self.issuer
    }

    pub fn enroll(&mut self, public: [u8; 32], device: impl Into<String>) {
        self.devices.insert(public, device.into());
    }

    pub fn unenroll(&mut self, device: &str) {
        self.devices.retain(|_, id| id != device);
    }

    /// `None` unpins: the name binds to its next embodiment's device again.
    pub fn pin(&mut self, robot: &ParticipantId, pin: Option<Pin>) -> Option<Pin> {
        match pin {
            Some(pin) => {
                self.names.insert(robot.clone(), pin.device.clone());
                self.pins.insert(robot.clone(), pin)
            }
            None => {
                self.names.remove(robot);
                self.pins.remove(robot)
            }
        }
    }

    pub fn host_instance(&self) -> u64 {
        self.host_instance
    }

    pub fn handshake(
        &mut self,
        rng: &mut dyn Rng,
        identity: &HostIdentity,
        request: &HandshakeRequest,
        access: &Access,
    ) -> Result<(Vec<u8>, Candidate), CtlError> {
        let participant = &request.participant;
        if let Some(why) =
            version::participant_revision_mismatch(participant.as_str(), request.wire_revision)
        {
            return Err(refused(CtlStatus::Incompatible, why));
        }
        let prologue = handshake::prologue(
            &self.tenant,
            &self.session,
            self.host_instance,
            participant.as_str(),
        )
        .map_err(|_| refused(CtlStatus::InvalidRequest, "a field over 65535 bytes"))?;
        let responder = IkResponder::read_request(rng, &identity.noise, &prologue, &request.noise)
            .map_err(|err| {
                refused(
                    CtlStatus::Unauthenticated,
                    format!(
                        "the handshake failed ({err}): the address is stale or names another \
                         host instance"
                    ),
                )
            })?;
        let device = self
            .devices
            .get(responder.initiator_static())
            .cloned()
            .ok_or_else(|| refused(CtlStatus::Unauthenticated, "this device is not enrolled"))?;
        self.check_name(participant, &device)?;
        let exhausted = || {
            refused(
                CtlStatus::Unsupported,
                "this host instance has issued every generation or key id; restart it",
            )
        };
        let generation = self.last_generation.checked_add(1).ok_or_else(exhausted)?;
        let up_key_id = self.issuer.next_key_id().ok_or_else(exhausted)?;
        let down_key_id = self.issuer.next_key_id().ok_or_else(exhausted)?;
        let accept = HandshakeAccept {
            generation,
            device: device.clone(),
            max_priority: access.max_priority(&device),
            host_sign_key: self.sign_public,
            host_instance: self.host_instance,
            up_key_id,
            down_key_id,
            datagram: self.datagram,
            wire_revision: version::WIRE_REVISION,
        };
        let (msg2, keys) = responder
            .accept(&codec::encode_handshake_accept(&accept))
            .map_err(|err| refused(CtlStatus::Unauthenticated, err))?;
        self.last_generation = generation;
        let (down, up) = keys.into_host(up_key_id, down_key_id);
        Ok((
            msg2,
            Candidate {
                participant: participant.clone(),
                device,
                generation,
                up_key_id,
                up,
                down,
            },
        ))
    }

    fn check_name(&self, participant: &ParticipantId, device: &str) -> Result<(), CtlError> {
        match self
            .pins
            .get(participant)
            .map(|p| &p.device)
            .or_else(|| self.names.get(participant))
        {
            Some(bound) if bound != device => Err(refused(
                CtlStatus::NotAuthorized,
                format!("name {participant} belongs to device {bound}"),
            )),
            _ => Ok(()),
        }
    }

    pub fn current(&self, participant: &ParticipantId) -> Option<u32> {
        self.current.get(participant).copied()
    }

    pub fn may_take_effect(
        &self,
        participant: &ParticipantId,
        device: &str,
        generation: u32,
    ) -> Result<(), CtlError> {
        if self.current(participant).is_some_and(|g| g >= generation) {
            return Err(refused(
                CtlStatus::Unauthenticated,
                format!("generation {generation} of {participant} is superseded"),
            ));
        }
        self.check_name(participant, device)
    }

    pub fn take_effect(&mut self, participant: &ParticipantId, device: &str, generation: u32) {
        self.current.insert(participant.clone(), generation);
        self.names
            .entry(participant.clone())
            .or_insert_with(|| device.to_string());
    }
}
