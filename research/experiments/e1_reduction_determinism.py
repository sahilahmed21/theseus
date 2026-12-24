"""E1/E2: reduction-order determinism, divergence growth, Adam write amplification.

Hypotheses
  H1  Ring all-reduce in float32 is not bitwise invariant to world size W.
  H2  A fixed binary tree over L logical shards is bitwise invariant for any
      power-of-two W dividing L (each worker reduces a contiguous subtree).
  H3  A 1-ULP-scale reduction difference grows during training (it is not a
      bounded per-run error), so "bounded numerical difference" must be a
      per-step guarantee, not an end-of-run one.
  H4  Dense Adam changes ~100% of params, m and v every step, so
      byte-level incremental checkpoints save ~nothing.

Run: python3 -I research/experiments/e1_reduction_determinism.py
"""
import numpy as np

L = 16  # logical data shards per global batch (fixed for the run)


def ring_allreduce(per_worker):
    """Emulate ring reduce-scatter accumulation order for each chunk."""
    W = len(per_worker)
    n = per_worker[0].size
    out = np.empty(n, np.float32)
    bounds = np.linspace(0, n, W + 1).astype(int)
    for c in range(W):
        a, b = bounds[c], bounds[c + 1]
        acc = per_worker[(c + 1) % W][a:b].copy()
        for k in range(2, W + 1):  # chunk c travels c+1, c+2, ..., c
            acc += per_worker[(c + k) % W][a:b]
        out[a:b] = acc
    return out


def tree(xs):
    xs = list(xs)
    while len(xs) > 1:
        xs = [xs[i] + xs[i + 1] for i in range(0, len(xs), 2)]
    return xs[0]


def physical_sum(shard_grads, W, mode):
    per = L // W
    if mode == "ring":  # each worker sums its shards left-to-right, then ring
        local = []
        for w in range(W):
            acc = shard_grads[w * per].copy()
            for j in range(1, per):
                acc += shard_grads[w * per + j]
            local.append(acc)
        return ring_allreduce(local) if W > 1 else local[0]
    # canonical: worker reduces its contiguous subtree, workers combine by tree
    local = [tree(shard_grads[w * per:(w + 1) * per]) for w in range(W)]
    return tree(local)


def h1_h2():
    rng = np.random.default_rng(0)
    g = [rng.standard_normal(1_000_000).astype(np.float32) * np.float32(10 ** rng.uniform(-3, 1)) for _ in range(L)]
    print("H1/H2: fraction of gradient elements that differ bitwise from the W=1 result")
    for mode in ("ring", "canonical"):
        ref = physical_sum(g, 1, mode)
        row = []
        for W in (2, 4, 8, 16):
            r = physical_sum(g, W, mode)
            row.append(f"W={W}: {np.count_nonzero(r != ref) / r.size:6.2%}")
        print(f"  {mode:9s}", " | ".join(row))


# ---------------- tiny MLP + Adam, gradients per logical shard ----------------
D_IN, H, D_OUT, PER_SHARD = 64, 256, 10, 32


def init(seed):
    r = np.random.default_rng(seed)
    return {"W1": (r.standard_normal((D_IN, H)) * 0.1).astype(np.float32),
            "W2": (r.standard_normal((H, D_OUT)) * 0.1).astype(np.float32)}


def grads(p, x, y):
    h = np.maximum(x @ p["W1"], 0)
    z = h @ p["W2"]
    z -= z.max(1, keepdims=True)
    pr = np.exp(z); pr /= pr.sum(1, keepdims=True)
    pr[np.arange(len(y)), y] -= 1
    dz = pr / (L * PER_SHARD)
    dW2 = h.T @ dz
    dh = dz @ p["W2"].T; dh[h <= 0] = 0
    return {"W1": (x.T @ dh).astype(np.float32), "W2": dW2.astype(np.float32)}


def adam(p, m, v, g, t, lr=np.float32(1e-3), b1=np.float32(0.9), b2=np.float32(0.999), eps=np.float32(1e-8)):
    for k in p:
        m[k] = b1 * m[k] + (1 - b1) * g[k]
        v[k] = b2 * v[k] + (1 - b2) * g[k] * g[k]
        mh = m[k] / (1 - b1 ** t); vh = v[k] / (1 - b2 ** t)
        p[k] = (p[k] - lr * mh / (np.sqrt(vh) + eps)).astype(np.float32)


def train(steps, W, mode, trace=None):
    data = np.random.default_rng(42)
    Wt = data.standard_normal((D_IN, D_OUT)).astype(np.float32)
    p = init(1)
    m = {k: np.zeros_like(a) for k, a in p.items()}
    v = {k: np.zeros_like(a) for k, a in p.items()}
    changed = []
    for t in range(1, steps + 1):
        shard_g = []
        for _ in range(L):
            x = data.standard_normal((PER_SHARD, D_IN)).astype(np.float32)
            y = (x @ Wt).argmax(1)
            shard_g.append(grads(p, x, y))
        g = {k: physical_sum([s[k].ravel() for s in shard_g], W, mode).reshape(p[k].shape) for k in p}
        old = [a.copy() for a in (*p.values(), *m.values(), *v.values())]
        adam(p, m, v, g, t)
        new = (*p.values(), *m.values(), *v.values())
        changed.append(sum(np.count_nonzero(a != b) for a, b in zip(old, new)) / sum(a.size for a in old))
        if trace is not None:
            trace.append({k: a.copy() for k, a in p.items()})
    return p, changed


def h3_h4():
    steps = 400
    ta, tb, tc, td = [], [], [], []
    _, changed = train(steps, 4, "ring", ta)
    train(steps, 8, "ring", tb)
    train(steps, 4, "canonical", tc)
    train(steps, 8, "canonical", td)
    print("\nH3: ring W=4 vs ring W=8, same data, same init")
    for t in (1, 10, 50, 100, 200, 400):
        a, b = ta[t - 1], tb[t - 1]
        num = np.sqrt(sum(np.sum((a[k].astype(np.float64) - b[k]) ** 2) for k in a))
        den = np.sqrt(sum(np.sum(a[k].astype(np.float64) ** 2) for k in a))
        frac = sum(np.count_nonzero(a[k] != b[k]) for k in a) / sum(a[k].size for k in a)
        print(f"  step {t:4d}: rel L2 diff {num / den:.3e}   params differing {frac:6.2%}")
    same = all(all(np.array_equal(x[k], y[k]) for k in x) for x, y in zip(tc, td))
    print(f"  canonical W=4 vs W=8 bitwise identical at all {steps} steps: {same}")
    print(f"\nH4: fraction of (params+m+v) elements changed per Adam step: "
          f"min {min(changed):.4f}  mean {np.mean(changed):.4f}")


if __name__ == "__main__":
    h1_h2()
    h3_h4()
