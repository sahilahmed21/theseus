"""E6: order-independent (reproducible) summation as an alternative to a fixed tree.

Idea (pre-rounding, after Demmel & Nguyen / Rump): agree on a global grid from the
max |x| (max is exact and associative), round every element to that grid as an
int64, sum integers (exact, so any order and any ring gives the same bits),
convert back once.

Hypotheses
  H9   Ring all-reduce over fixed-point int64 is bitwise invariant to W, to ring
       start, and to any permutation of logical shards (stronger than a fixed tree).
  H10  Its error vs the exact sum is no worse than a float32 tree, given enough
       fractional bits; cost is 2x bytes (int64 vs float32) + one max-allreduce.

Run: python3 -I research/experiments/e6_reproducible_sum.py
"""
import math
import numpy as np

L, N = 16, 200_000
rng = np.random.default_rng(3)
shards = [(rng.standard_normal(N) * 10 ** rng.uniform(-4, 1)).astype(np.float32) for _ in range(L)]
exact = np.array([math.fsum(v) for v in np.stack(shards).astype(np.float64).T])


def to_fixed(x, scale):
    return np.rint(x.astype(np.float64) * scale).astype(np.int64)


def grid(xs):
    m = max(float(np.max(np.abs(x))) for x in xs)   # one max-allreduce; exact in any order
    # leave log2(L)+1 bits of headroom so the int64 sum cannot overflow
    e = math.frexp(m)[1]
    return 2.0 ** (62 - e - math.ceil(math.log2(L)) - 1)


def ring_int(per_worker, start):
    W = len(per_worker)
    out = np.empty_like(per_worker[0])
    b = np.linspace(0, out.size, W + 1).astype(int)
    for c in range(W):
        acc = per_worker[(c + start) % W][b[c]:b[c + 1]].copy()
        for k in range(1, W):
            acc += per_worker[(c + start + k) % W][b[c]:b[c + 1]]
        out[b[c]:b[c + 1]] = acc
    return out


def repro_sum(order, W, start):
    s = grid(shards)
    fx = [to_fixed(shards[l], s) for l in order]
    per = L // W
    local = [np.sum(np.stack(fx[w * per:(w + 1) * per]), axis=0) for w in range(W)]
    return (ring_int(local, start).astype(np.float64) / s).astype(np.float32)


def tree(xs):
    xs = list(xs)
    while len(xs) > 1:
        xs = [xs[i] + xs[i + 1] for i in range(0, len(xs), 2)]
    return xs[0]


ref = repro_sum(list(range(L)), 1, 0)
variants = [(W, st, perm) for W in (2, 4, 8, 16) for st in (0, 1) for perm in (False, True)]
same = 0
for W, st, perm in variants:
    order = list(rng.permutation(L)) if perm else list(range(L))
    same += np.array_equal(repro_sum(order, W, st), ref)
print(f"H9: fixed-point ring, {len(variants)} (W, ring start, shard permutation) variants bitwise equal to W=1: {same}/{len(variants)}")

ft = tree(shards)
ex32 = exact.astype(np.float32)
for name, r in (("float32 fixed tree", ft), ("fixed-point int64", ref)):
    rel = np.abs(r.astype(np.float64) - exact) / np.maximum(np.abs(exact), 1e-30)
    print(f"H10: {name:20s} max rel err {rel.max():.2e}  median {np.median(rel):.2e}  "
          f"== correctly rounded exact: {np.mean(r == ex32):.2%}")
print("     cost: int64 payload = 2x float32 bytes, plus one scalar max-allreduce per tensor")
