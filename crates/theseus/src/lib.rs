//! Store, coordinator and worker arrive in M2 and M3.

use sha2::{Digest, Sha256};

/// SPEC section 5: SHA-256 over a shard's record indices, each u64 LE, in order.
pub fn sample_hash(ids: &[u64]) -> [u8; 32] {
    let bytes: Vec<u8> = ids.iter().flat_map(|i| i.to_le_bytes()).collect();
    Sha256::digest(bytes).into()
}
