#!/usr/bin/env python3
"""Independent implementation of SPEC section 5: the data plan D_R(t).

Stdlib only, written from the SPEC and never from the Rust code. This is the
first piece of check.py. Output: one line per (step, shard):
    t s sha256(ids as u64 LE) id,id,...
"""
import argparse
import hashlib
import struct

M32 = 0xFFFFFFFF


def philox4x32(key, ctr):
    k0, k1 = key
    c0, c1, c2, c3 = ctr
    for r in range(10):
        if r:
            k0, k1 = (k0 + 0x9E3779B9) & M32, (k1 + 0xBB67AE85) & M32
        hi0, lo0 = divmod(0xD2511F53 * c0, 1 << 32)
        hi1, lo1 = divmod(0xCD9E8D57 * c2, 1 << 32)
        c0, c1, c2, c3 = hi1 ^ c1 ^ k0, lo1, hi0 ^ c3 ^ k1, lo0
    return (c0, c1, c2, c3)


def permute(seed, epoch, n, i):
    k = 0
    while (1 << k) < n:
        k += 2
    half = k // 2
    mask = (1 << half) - 1
    key = (seed & M32, seed >> 32)
    while True:
        left, right = i >> half, i & mask
        for j in range(4):
            left, right = right, left ^ (philox4x32(key, (epoch, j, right, 0))[0] & mask)
        i = (left << half) | right
        if i < n:  # cycle-walking
            return i


def shard_ids(seed, records, batch, shards, t, s):
    size = batch // shards
    start = t * batch + s * size
    return [permute(seed, p // records, records, p % records) for p in range(start, start + size)]


def main():
    ap = argparse.ArgumentParser()
    for name in ("seed", "records", "batch", "shards", "steps"):
        ap.add_argument("--" + name, type=int, required=True)
    a = ap.parse_args()
    assert a.batch % a.shards == 0
    # Random123 kat_vectors, philox4x32 10.
    assert philox4x32((0, 0), (0, 0, 0, 0)) == (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)
    for t in range(a.steps):
        for s in range(a.shards):
            ids = shard_ids(a.seed, a.records, a.batch, a.shards, t, s)
            digest = hashlib.sha256(struct.pack("<%dQ" % len(ids), *ids)).hexdigest()
            print(t, s, digest, ",".join(map(str, ids)))


if __name__ == "__main__":
    main()
