use crate::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("a length-prefixed field is over 65535 bytes")]
pub struct LpTooLong;

pub fn lp_prefix(x: &[u8]) -> Result<[u8; 2], LpTooLong> {
    u16::try_from(x.len())
        .map(u16::to_le_bytes)
        .map_err(|_| LpTooLong)
}

/// `u16` little-endian length ‖ `x`.
pub fn push_lp(out: &mut Vec<u8>, x: &[u8]) -> Result<(), LpTooLong> {
    out.extend_from_slice(&lp_prefix(x)?);
    out.extend_from_slice(x);
    Ok(())
}

pub(crate) fn hash_labelled(label: &[u8], fields: &[&[u8]]) -> Result<[u8; 32], LpTooLong> {
    use blake2::Digest;
    let prefix = lp_prefix(label)?;
    let mut hash = blake2::Blake2s256::new();
    hash.update(prefix);
    hash.update(label);
    for field in fields {
        hash.update(field);
    }
    Ok(hash.finalize().into())
}

/// BLAKE2s-256 keyed with `key`, over `lp(label) ‖ fields`.
pub fn kdf(key: &[u8; 32], label: &[u8], fields: &[&[u8]]) -> Result<[u8; 32], LpTooLong> {
    use blake2::digest::{KeyInit, Mac};
    let prefix = lp_prefix(label)?;
    let mut mac = <blake2::Blake2sMac256 as KeyInit>::new_from_slice(key)
        .unwrap_or_else(|_| unreachable!("a 32-byte key is a valid BLAKE2s key"));
    mac.update(&prefix);
    mac.update(label);
    for field in fields {
        mac.update(field);
    }
    Ok(mac.finalize().into_bytes().into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lp_prefixes_the_little_endian_length() {
        let mut out = Vec::new();
        push_lp(&mut out, b"abc").unwrap();
        push_lp(&mut out, b"").unwrap();
        assert_eq!(out, [3, 0, b'a', b'b', b'c', 0, 0]);
        assert_eq!(lp_prefix(&[7; 0x0102]), Ok([0x02, 0x01]));
    }

    #[test]
    fn lp_takes_65535_bytes_and_rejects_more() {
        assert_eq!(lp_prefix(&[0; 65_535]), Ok([0xff, 0xff]));
        let over = [0; 65_536];
        let mut out = vec![1];
        assert_eq!(push_lp(&mut out, &over), Err(LpTooLong));
        assert_eq!(out, [1], "never truncates or writes a partial field");
    }
}
