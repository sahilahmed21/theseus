//! SPEC section 5: Philox-4x32-10, the Feistel epoch permutation and the plan.

/// Philox-4x32-10 (Salmon et al., Random123).
pub fn philox4x32(mut key: [u32; 2], mut ctr: [u32; 4]) -> [u32; 4] {
    for round in 0..10 {
        if round > 0 {
            key = [key[0].wrapping_add(0x9E37_79B9), key[1].wrapping_add(0xBB67_AE85)];
        }
        let p0 = 0xD251_1F53u64 * ctr[0] as u64;
        let p1 = 0xCD9E_8D57u64 * ctr[2] as u64;
        ctr = [(p1 >> 32) as u32 ^ ctr[1] ^ key[0], p1 as u32, (p0 >> 32) as u32 ^ ctr[3] ^ key[1], p0 as u32];
    }
    ctr
}

/// `(seed_lo, seed_hi)`.
pub(crate) fn key(seed: u64) -> [u32; 2] {
    [seed as u32, (seed >> 32) as u32]
}

/// `perm_epoch(index)` over [0, n): a 4-round balanced Feistel network over
/// [0, 2^k), k the smallest even number with 2^k >= n, with cycle-walking.
pub fn permute(seed: u64, epoch: u32, n: u64, index: u64) -> u64 {
    assert!(index < n && n <= 1 << 62);
    let mut half = 0;
    while (1u64 << (2 * half)) < n {
        half += 1;
    }
    let mask = (1u64 << half) - 1;
    let mut x = index;
    loop {
        let (mut left, mut right) = (x >> half, x & mask);
        for round in 0..4 {
            let f = philox4x32(key(seed), [epoch, round, right as u32, 0])[0] as u64 & mask;
            (left, right) = (right, left ^ f);
        }
        x = (left << half) | right;
        if x < n {
            return x;
        }
    }
}

/// The parts of R that determine which samples a step consumes.
#[derive(Clone, Copy, Debug)]
pub struct DataSpec {
    pub seed: u64,
    pub records: u64,
    pub batch: u64,
    pub shards: u64,
}

/// `D_R(t)`: the record indices of each shard of step t, in order.
pub fn plan(d: DataSpec, t: u64) -> Vec<Vec<u64>> {
    assert!(d.records > 0 && d.shards > 0 && d.batch.is_multiple_of(d.shards));
    let size = d.batch / d.shards;
    let sample = |p: u64| {
        let epoch = u32::try_from(p / d.records).expect("epoch fits the u32 counter word");
        permute(d.seed, epoch, d.records, p % d.records)
    };
    (0..d.shards)
        .map(|s| {
            let start = t * d.batch + s * size;
            (start..start + size).map(sample).collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Official known-answer vectors, `philox4x32 10` lines of
    /// github.com/DEShawResearch/random123/blob/main/tests/kat_vectors
    #[test]
    fn philox_known_answers() {
        assert_eq!(philox4x32([0; 2], [0; 4]), [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]);
        assert_eq!(philox4x32([u32::MAX; 2], [u32::MAX; 4]), [0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd]);
        assert_eq!(
            philox4x32([0xa4093822, 0x299f31d0], [0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344]),
            [0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1]
        );
    }

    #[test]
    fn feistel_is_a_bijection() {
        for n in [1u64, 2, 3, 4000, 4095, 4096, 4097] {
            for (seed, epoch) in [(0, 0), (42, 1), (u64::MAX, 4)] {
                let mut seen = vec![false; n as usize];
                for i in 0..n {
                    let v = permute(seed, epoch, n, i) as usize;
                    assert!(!std::mem::replace(&mut seen[v], true), "n={n}: {v} twice");
                }
            }
        }
    }

    #[test]
    fn each_epoch_is_consumed_once_across_straddling_batches() {
        let d = DataSpec { seed: 5, records: 100, batch: 16, shards: 4 };
        let stream: Vec<u64> = (0..25).flat_map(|t| plan(d, t).concat()).collect(); // 400 = 4 epochs
        for epoch in stream.chunks(100) {
            let mut e = epoch.to_vec();
            e.sort_unstable();
            assert!(e.iter().copied().eq(0..100));
        }
        assert_ne!(stream[..100], stream[100..200]);
    }
}
