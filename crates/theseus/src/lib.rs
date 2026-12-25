//! Store, coordinator and CLI plumbing around the pure `theseus-bits` core.

pub mod coordinator;
pub mod error;
pub mod format;
pub mod fp;
pub mod pool;
pub mod shard;
pub mod store;
pub mod worker;

use sha2::{Digest, Sha256};

pub type Hash = [u8; 32];

pub fn sha256(bytes: &[u8]) -> Hash {
    Sha256::digest(bytes).into()
}

pub fn hex(hash: &Hash) -> String {
    hash.iter().map(|b| format!("{b:02x}")).collect()
}

/// Exactly 64 lowercase hex characters (SPEC 6.1).
pub fn is_hash(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

pub fn f32_bytes<'a>(values: impl IntoIterator<Item = &'a f32>) -> Vec<u8> {
    values.into_iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub fn f32_from_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

/// SPEC section 5: SHA-256 over a shard's record indices, each u64 LE, in order.
pub fn sample_hash(ids: &[u64]) -> Hash {
    let bytes: Vec<u8> = ids.iter().flat_map(|i| i.to_le_bytes()).collect();
    sha256(&bytes)
}
