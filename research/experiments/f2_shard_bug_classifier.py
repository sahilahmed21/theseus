"""F2: logical sharding, and how to tell a *semantic* (math) bug from an
*execution-order* (distributed) effect.

Model: softmax regression over variable-length sequences (token-level loss,
like a GPT's next-token loss). Global batch = 16 sequences, L = 8 logical
shards of 2 sequences each. Gradient is compared across worker counts W.

Variants
  spec        g_s = sum of per-token grads in shard s (fixed order);
              G = tree_over_shards(g_0..g_7) / N_tokens_global.
              Workers only decide WHO computes g_s, never how it is combined.
  order_bug   each worker sums its own shards sequentially, reducer sums the
              W worker partials: same math, different evaluation tree.
  mean_bug    each worker divides by its OWN token count, reducer averages the
              W results (the 2024 HF gradient-accumulation loss bug class).

Classifier hypothesis (H): compare W=1 vs W=k in float32 AND in float64.
  spec      -> 0 in both.
  order     -> ~1e-7 relative in f32, ~1e-16 in f64 (shrinks with precision).
  semantic  -> same large relative diff in f32 and f64 (does not shrink).

Run: python3 -I research/experiments/f2_shard_bug_classifier.py
"""
import numpy as np

V, D, NSEQ, L = 50, 16, 16, 8


def make_data():
    r = np.random.default_rng(0)
    lens = r.integers(1, 65, NSEQ)
    seqs = [(r.standard_normal((n, D)), r.integers(0, V, n)) for n in lens]
    w = r.standard_normal((D, V)) * 0.1
    return seqs, w, lens


def token_grad_sum(w, seqs, dt):
    """Sum over tokens of d(CE)/dw, fixed order: one GEMM per shard."""
    x = np.concatenate([s[0] for s in seqs]).astype(dt)
    y = np.concatenate([s[1] for s in seqs])
    z = x @ w.astype(dt)
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    p[np.arange(len(y)), y] -= 1
    return x.T @ p, len(y)


def tree(parts):
    while len(parts) > 1:
        parts = [parts[i] + parts[i + 1] if i + 1 < len(parts) else parts[i] for i in range(0, len(parts), 2)]
    return parts[0]


def grad(variant, W, seqs, w, dt):
    shards = [seqs[2 * s: 2 * s + 2] for s in range(L)]
    g = [token_grad_sum(w, sh, dt) for sh in shards]  # (sum, ntok) per logical shard
    owner = [s * W // L for s in range(L)]  # contiguous assignment; works for any W, not only W | L
    ntot = sum(n for _, n in g)
    if variant == "spec":
        return tree([gs for gs, _ in g]) / dt(ntot)
    per_worker = []
    for k in range(W):
        mine = [g[s] for s in range(L) if owner[s] == k]
        acc = mine[0][0].copy()
        for gs, _ in mine[1:]:
            acc = acc + gs
        per_worker.append((acc, sum(n for _, n in mine)))
    if variant == "order_bug":
        acc = per_worker[0][0]
        for a, _ in per_worker[1:]:
            acc = acc + a
        return acc / dt(ntot)
    if variant == "mean_bug":
        return sum(a / dt(n) for a, n in per_worker) / dt(W)
    raise ValueError(variant)


def main():
    seqs, w, lens = make_data()
    print(f"tokens per sequence: {lens.tolist()}  (total {lens.sum()})")
    for variant in ("spec", "order_bug", "mean_bug"):
        for dt in (np.float32, np.float64):
            base = grad(variant, 1, seqs, w, dt)
            cells = []
            for W in (2, 3, 4, 8):
                g = grad(variant, W, seqs, w, dt)
                rel = float(np.abs(g - base).max() / np.abs(base).max())
                cells.append(f"W={W}: {'bitwise' if np.array_equal(g, base) else f'{rel:.1e}'}")
            print(f"{variant:9s} {dt.__name__:7s} vs W=1 -> " + ", ".join(cells))


if __name__ == "__main__":
    main()
