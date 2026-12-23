/// The only index that carries annotations.
pub(super) const OCI_INDEX: &str = "application/vnd.oci.image.index.v1+json";
pub(super) const DOCKER_MEDIA_PREFIX: &str = "application/vnd.docker.";
/// What docker writes when every descriptor is a Docker manifest.
#[cfg(test)]
pub(super) const DOCKER_MANIFEST_LIST: &str =
    "application/vnd.docker.distribution.manifest.list.v2+json";

pub(super) const REFERENCE_TYPE: &str = "vnd.docker.reference.type";
pub(super) const REFERENCE_DIGEST: &str = "vnd.docker.reference.digest";
pub(super) const ATTESTATION: &str = "attestation-manifest";
