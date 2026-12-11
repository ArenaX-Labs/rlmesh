//! USB provisioning for a networked board: the framing, checksums and
//! messages `rlmesh devices provision` and the board exchange over a serial
//! link, with no allocation and no I/O.
//!
//! - [`crc`]: CRC-16/CCITT-FALSE over a frame, CRC-32 over a stored record;
//! - [`cobs`]: COBS encoding without a copy of the source, and a byte-at-a-time decoder into
//!   a fixed buffer;
//! - [`frame`]: `type | seq | payload | crc` frames on top of both;
//! - [`msg`]: the errors and receivers every message shares;
//! - [`provision`]: the provisioning messages, with exact lengths and reserved-bit checks.

#![no_std]
#![warn(missing_docs)]

pub mod cobs;
pub mod crc;
pub mod frame;
pub mod msg;
pub mod provision;
