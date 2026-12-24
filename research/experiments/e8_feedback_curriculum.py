"""E8: does reduction-order noise become *data* divergence under a feedback
curriculum? ODM (arXiv 2312.02406) updates the mixture every step from per-domain
training loss (Exp3). The batch at t+1 then depends on S_t.

Hypothesis (model: softmax regression, convex)
  H14  With float32 ring reduction, W=4 and W=8 runs pick different sources for
       some samples after a while (an L0 violation), even though the plan function,
       seed and data are identical. With a canonical tree they never diverge.
       So under L1, the policy must be logged; under L2 it can be recomputed.

Run: python3 -I research/experiments/e8_feedback_curriculum.py [hidden_width]
"""
import numpy as np

import sys
L, PER, D, C, NSRC, STEPS = 16, 16, 64, 10, 3, 1500
HID = int(sys.argv[1]) if len(sys.argv) > 1 else 0   # 0 = softmax regression (convex); >0 = MLP hidden width
SEED = 5
TEACH = [np.random.default_rng(50 + s).standard_normal((D, C)).astype(np.float32) for s in range(NSRC)]


def philox(*c):
    return np.random.Generator(np.random.Philox(key=SEED, counter=list(c) + [0] * (4 - len(c))))


def ring(parts):
    W = len(parts); out = np.empty_like(parts[0]); b = np.linspace(0, out.size, W + 1).astype(int)
    for c in range(W):
        acc = parts[(c + 1) % W][b[c]:b[c + 1]].copy()
        for k in range(2, W + 1):
            acc += parts[(c + k) % W][b[c]:b[c + 1]]
        out[b[c]:b[c + 1]] = acc
    return out


def tree(xs):
    xs = list(xs)
    while len(xs) > 1:
        xs = [xs[i] + xs[i + 1] for i in range(0, len(xs), 2)]
    return xs[0]


def reduce(vals, W, mode):
    per = L // W
    if mode == "tree":
        return tree([tree(vals[w * per:(w + 1) * per]) for w in range(W)])
    local = []
    for w in range(W):
        a = vals[w * per].copy()
        for j in range(1, per):
            a += vals[w * per + j]
        local.append(a)
    return ring(local)


def run(W, mode):
    if HID:
        w = np.concatenate([(philox(0, 9).standard_normal(D * HID) * 0.1), (philox(0, 8).standard_normal(HID * C) * 0.1)]).astype(np.float32)
    else:
        w = (philox(0, 9).standard_normal(D * C) * 0.01).astype(np.float32)
    m = np.zeros_like(w); v = np.zeros_like(w)
    logw = np.zeros(NSRC)                      # Exp3 log-weights
    choices, pis, ws = [], [], []
    for t in range(STEPS):
        pi = np.exp(logw - logw.max()); pi = 0.9 * pi / pi.sum() + 0.1 / NSRC
        grads, loss_by_src, cnt = [], np.zeros((L, NSRC), np.float32), np.zeros((L, NSRC), np.float32)
        step_choice = []
        for l in range(L):
            r = philox(1, t, l)
            src = np.searchsorted(np.cumsum(pi), r.random(PER))
            src = np.minimum(src, NSRC - 1)
            step_choice.append(src)
            x = r.standard_normal((PER, D)).astype(np.float32)
            y = np.array([np.argmax(x[i] @ TEACH[s]) for i, s in enumerate(src)])
            if HID:
                W1 = w[:D * HID].reshape(D, HID); W2 = w[D * HID:].reshape(HID, C)
                h = np.maximum(x @ W1, 0); z = h @ W2
            else:
                z = x @ w.reshape(D, C)
            z = z - z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
            nll = -np.log(p[np.arange(PER), y] + 1e-12).astype(np.float32)
            for s in range(NSRC):
                loss_by_src[l, s] = nll[src == s].sum(); cnt[l, s] = (src == s).sum()
            p[np.arange(PER), y] -= 1
            dz = (p / (L * PER)).astype(np.float32)
            if HID:
                dh = dz @ W2.T; dh[h <= 0] = 0
                grads.append(np.concatenate([(x.T @ dh).ravel(), (h.T @ dz).ravel()]).astype(np.float32))
            else:
                grads.append((x.T @ dz).astype(np.float32).ravel())
        choices.append(np.concatenate(step_choice)); pis.append(pi.copy())
        g = reduce(grads, W, mode)
        tot_loss = reduce([loss_by_src[l] for l in range(L)], W, mode)   # also a distributed reduction
        tot_cnt = cnt.sum(0)
        m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
        w = (w - 1e-2 * (m / (1 - 0.9 ** (t + 1))) / (np.sqrt(v / (1 - 0.999 ** (t + 1))) + 1e-8)).astype(np.float32)
        reward = tot_loss / np.maximum(tot_cnt, 1)                       # ODM: loss as reward
        logw += 0.05 * reward / pi
        ws.append(w.copy())
    return choices, np.array(pis), ws


print(f"model: {'MLP hidden=' + str(HID) if HID else 'softmax regression (convex)'}")
for mode in ("ring", "tree"):
    (a, pa, wa), (b, pb, wb) = run(4, mode), run(8, mode)
    dpi = np.abs(pa - pb).max(1)
    rel = [np.linalg.norm(wa[t] - wb[t]) / np.linalg.norm(wa[t]) for t in range(STEPS)]
    print(f"     [{mode}] max|Δπ| at steps 10/100/1000/last: {dpi[9]:.1e} {dpi[99]:.1e} {dpi[999]:.1e} {dpi[-1]:.1e}; "
          f"rel param diff same steps: {rel[9]:.1e} {rel[99]:.1e} {rel[999]:.1e} {rel[-1]:.1e}; "
          f"expected source flips ≈ draws x mean|Δπ| = {L * PER * STEPS * dpi.mean():.3f}")
    diff_steps = [t for t in range(STEPS) if not np.array_equal(a[t], b[t])]
    if diff_steps:
        t0 = diff_steps[0]
        frac = np.mean([np.mean(a[t] != b[t]) for t in range(t0, STEPS)])
        print(f"H14 [{mode}] W=4 vs W=8: first step with a different sample source: {t0}; "
              f"steps differing afterwards {len(diff_steps)}/{STEPS - t0}; mean fraction of samples moved {frac:.2%}")
    else:
        print(f"H14 [{mode}] W=4 vs W=8: identical sample sources at all {STEPS} steps")
