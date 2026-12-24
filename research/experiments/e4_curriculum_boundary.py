"""E4: when does a curriculum (mixture) change take effect, and what does the
simple baseline cost?

Designs
  A  mixed pipeline: loader mixes + packs batches, prefetch depth P global batches
  B  per-source queues + just-in-time (JIT) plan: tokenized documents are
     prefetched per source (policy independent); the mixture is applied when the
     step's plan is fixed, k steps ahead of execution (plan-ahead depth k).

Hypotheses
  H5  In A, old-policy tokens after a decision = P x batch tokens (lag grows with
      prefetch depth). In B, lag = k steps and is independent of I/O prefetch.
  H6  The JIT plan step (source choice + concat-and-chunk packing) is cheap
      relative to a training step, so k = 1 is affordable.
  H7  B is deterministic under crash recovery when the manifest records only the
      policy log and per-source cursors (no buffers): recovered batches equal
      uninterrupted batches, bitwise.
  H8  Bin packing without document splitting has a cost when its open-bin state
      is flushed per step (to stay stateless): measure padding waste.

Run: python3 -I research/experiments/e4_curriculum_boundary.py
"""
import hashlib
import time
import numpy as np

SEED, SEQ, ROWS, NSRC = 11, 4096, 256, 3
BATCH_TOK = SEQ * ROWS


def philox(*c):
    return np.random.Generator(np.random.Philox(key=SEED, counter=list(c) + [0] * (4 - len(c))))


def doc_len(src, idx):
    """Length of document idx of source src: a pure function (stands in for an index)."""
    r = philox(7, src, idx)
    return int(min(max(r.lognormal(6.5 + 0.3 * src, 1.0), 16), 32768))


# ---------------- H5: lag ----------------
def lag_tokens(design, depth):
    """Decision arrives while step s executes; count tokens trained under the old policy after s."""
    if design == "A":
        return depth * BATCH_TOK       # batches s+1..s+P were mixed before the decision
    return (depth - 1) * BATCH_TOK     # plans for s+1..s+k-1 were fixed; s+k uses new policy


# ---------------- H6/H7: JIT plan with cursor-only state ----------------
def plan(step, policy, cursors, carry):
    """Concat-and-chunk: pick a source per document by policy, slice SEQ windows.
    State = per-source cursors + carry (src, doc, offset) of the last partial doc."""
    cursors = list(cursors)
    need = BATCH_TOK
    r = philox(3, step)
    pieces = []
    if carry is not None:
        src, idx, off = carry
        n = doc_len(src, idx) - off
        take = min(n, need)
        pieces.append((src, idx, off, take)); need -= take
        carry = (src, idx, off + take) if take < n else None
    while need > 0:
        src = int(r.choice(NSRC, p=policy))
        idx = cursors[src]; cursors[src] += 1
        n = doc_len(src, idx)
        take = min(n, need)
        pieces.append((src, idx, 0, take)); need -= take
        if take < n:
            carry = (src, idx, take)
    digest = hashlib.sha256(np.array(pieces, dtype=np.int64).tobytes()).hexdigest()[:16]
    return digest, cursors, carry, pieces


def run(steps, policy_log, crash_at=None):
    """policy_log: list of (effective_step, weights). Manifest = (step, cursors, carry, policy_log)."""
    manifest = (0, [0] * NSRC, None)
    out = {}
    t = 0
    crashed = False
    while t < steps:
        step, cursors, carry = manifest
        pol = max((p for p in policy_log if p[0] <= step), key=lambda p: p[0])[1]
        d, cursors, carry, _ = plan(step, pol, cursors, carry)
        if crash_at == step and not crashed:
            crashed = True               # lose volatile state, recover from last manifest
            continue
        out[step] = d
        manifest = (step + 1, cursors, carry)
        t = step + 1
    return out


def bin_pack_waste(flush_every, steps=8):
    """Best-fit without splitting; open bins flushed every `flush_every` steps."""
    cursors, waste, used = [0] * NSRC, 0, 0
    pol = [0.5, 0.3, 0.2]
    r = philox(5)
    for chunk in range(0, steps, flush_every):
        docs = []
        tok = 0
        while tok < BATCH_TOK * flush_every:
            s = int(r.choice(NSRC, p=pol)); n = min(doc_len(s, cursors[s]), SEQ); cursors[s] += 1
            docs.append(n); tok += n
        bins = []
        for n in sorted(docs, reverse=True):
            best = -1
            for i, b in enumerate(bins):
                if SEQ - b >= n and (best < 0 or b > bins[best]):
                    best = i
            if best < 0:
                bins.append(n)
            else:
                bins[best] += n
        waste += sum(SEQ - b for b in bins); used += len(bins) * SEQ
    return waste / used


def main():
    print("H5 (analytic): old-policy tokens consumed after a mixture decision, global batch = 1,048,576 tokens")
    print("    A lag depends on I/O prefetch depth P; B lag depends only on plan-ahead k (any P)")
    for d in (1, 2, 4, 8, 16):
        print(f"  P={d:2d}: A {lag_tokens('A', d) / 1e6:5.1f}M   |  k={d:2d}: B {lag_tokens('B', d) / 1e6:5.1f}M")

    pol = [0.5, 0.3, 0.2]
    t0 = time.perf_counter()
    reps = 20
    st = (0, [0] * NSRC, None)
    for s in range(reps):
        _, c, carry, pieces = plan(s, pol, st[1], st[2]); st = (s + 1, c, carry)
    dt = (time.perf_counter() - t0) / reps
    print(f"\nH6: JIT plan for one 1M-token global batch in pure Python: {dt * 1e3:.1f} ms "
          f"({len(pieces)} documents), state = {NSRC} cursors + 1 carry tuple")

    log = [(0, (0.5, 0.3, 0.2)), (6, (0.2, 0.2, 0.6))]  # math-heavy policy from step 6
    ref = run(12, log)
    ok = all(run(12, log, crash_at=c) == ref for c in range(12))
    print(f"\nH7: crash at every step, recover from (cursors, carry, policy log): batches bitwise equal: {ok}")
    late = run(12, [(0, (0.5, 0.3, 0.2)), (7, (0.2, 0.2, 0.6))])
    first_diff = min(s for s in ref if ref[s] != late[s])
    print(f"    effective-step 6 vs 7 histories first differ at step {first_diff} (boundary is exact)")

    print("\nH8: best-fit packing without splitting, padding waste vs flush window")
    for f in (1, 2, 8):
        print(f"  flush every {f} step(s): waste {bin_pack_waste(f):.3%}")


if __name__ == "__main__":
    main()
