#!/usr/bin/env python3
"""O3 for the GPT ops (PLAN M5): an independent float64 NumPy forward/backward,
checked against central finite differences, against the f32 Rust kernels.

    oracle_gpt.py        every op, one block, a 2-layer GPT
    oracle_gpt.py nc     the causal-mask negative control, on both builds

The Rust side is reached through `examples/op_io.rs` (arrays on stdin/stdout).
"""
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MASK = "inject-mask-off-by-one"

# Calibrated at M5a (TESTING 1): 10x the maximum of max|a - b| / max|b| over
# every output of every case below; see OBSERVED in the output.
RTOL = 1.4e-5
GRADCHECK_TOL = 1e-6
EPS = 1e-5  # RMSNorm
K, C = np.sqrt(2 / np.pi), 0.044715  # GELU-tanh
BLOCK_NAMES = ["ln1", "wq", "wk", "wv", "wo", "ln2", "w1", "w2"]


# --- ops: each forward returns (output, cache), each backward the input grads

def embed(wte, wpe, tokens):
    return wte[tokens] + wpe[:tokens.shape[1]]


def embed_bwd(wte, wpe, tokens, dx):
    dwte, dwpe = np.zeros_like(wte), np.zeros_like(wpe)
    np.add.at(dwte, tokens, dx)
    dwpe[:tokens.shape[1]] = dx.sum(0)
    return dwte, dwpe


def rms(x, g):
    s = np.sqrt((x * x).mean(-1, keepdims=True) + EPS)
    return g * x / s, (x, g, s)


def rms_bwd(cache, dy):
    x, g, s = cache
    u = dy * g
    dx = u / s - x * (u * x).sum(-1, keepdims=True) / (x.shape[-1] * s ** 3)
    return dx, (dy * x / s).reshape(-1, x.shape[-1]).sum(0)


def gelu(x):
    t = np.tanh(K * (x + C * x ** 3))
    return 0.5 * x * (1 + t), (x, t)


def gelu_bwd(cache, dy):
    x, t = cache
    return dy * (0.5 * (1 + t) + 0.5 * x * (1 - t * t) * K * (1 + 3 * C * x * x))


def heads_split(m, h):  # [n, t, d] -> [n, h, t, d / h]
    n, t, d = m.shape
    return m.reshape(n, t, h, d // h).transpose(0, 2, 1, 3)


def heads_join(m):
    n, h, t, dh = m.shape
    return m.transpose(0, 2, 1, 3).reshape(n, t, h * dh)


def attn(q, k, v, h):
    q, k, v = (heads_split(m, h) for m in (q, k, v))
    t, scale = q.shape[2], np.sqrt(q.shape[3])
    s = np.where(np.tril(np.ones((t, t), bool)), q @ k.swapaxes(-1, -2) / scale, -np.inf)
    p = np.exp(s - s.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    return heads_join(p @ v), (q, k, v, p, h, scale)


def attn_bwd(cache, do):
    q, k, v, p, h, scale = cache
    do = heads_split(do, h)
    dp = do @ v.swapaxes(-1, -2)
    ds = p * (dp - (p * dp).sum(-1, keepdims=True)) / scale  # p = 0 above the diagonal
    return heads_join(ds @ k), heads_join(ds.swapaxes(-1, -2) @ q), heads_join(p.swapaxes(-1, -2) @ do)


def head(wte, h, targets):
    """Returns (losses, the head's dwte, dh)."""
    z = h @ wte.T
    z = z - z.max(-1, keepdims=True)
    logsum = np.log(np.exp(z).sum(-1, keepdims=True))
    losses = (logsum - np.take_along_axis(z, targets[..., None], -1))[..., 0]
    dz = np.exp(z - logsum) - np.eye(len(wte))[targets]
    return losses, dz.reshape(-1, len(wte)).T @ h.reshape(-1, wte.shape[1]), dz @ wte


def outer(x, dy):  # dW of y = x @ W, over all tokens
    return x.reshape(-1, x.shape[-1]).T @ dy.reshape(-1, dy.shape[-1])


def block(p, x, h):
    ln1, wq, wk, wv, wo, ln2, w1, w2 = p
    h1, n1 = rms(x, ln1)
    o, a = attn(h1 @ wq, h1 @ wk, h1 @ wv, h)
    x = x + o @ wo
    h2, n2 = rms(x, ln2)
    g, f = gelu(h2 @ w1)
    return x + g @ w2, (p, h1, n1, a, o, h2, n2, f, g)


def block_bwd(cache, dout):
    (ln1, wq, wk, wv, wo, ln2, w1, w2), h1, n1, a, o, h2, n2, f, g = cache
    dz = gelu_bwd(f, dout @ w2.T)
    dn2, dln2 = rms_bwd(n2, dz @ w1.T)
    dx = dout + dn2
    dq, dk, dv = attn_bwd(a, dx @ wo.T)
    dn1, dln1 = rms_bwd(n1, dq @ wq.T + dk @ wk.T + dv @ wv.T)
    grads = [dln1, outer(h1, dq), outer(h1, dk), outer(h1, dv), outer(o, dx), dln2, outer(h2, dz), outer(g, dout)]
    return dx + dn1, grads


def gpt(params, tokens, targets, heads):
    """Returns (logits, loss sum, grads in the order of params)."""
    wte, wpe, *blocks, lnf = params
    x = embed(wte, wpe, tokens)
    caches = []
    for l in range(len(blocks) // 8):
        x, c = block(blocks[8 * l:8 * l + 8], x, heads)
        caches.append(c)
    h, nf = rms(x, lnf)
    losses, dwte, dh = head(wte, h, targets)
    dx, dlnf = rms_bwd(nf, dh)
    grads = []
    for c in reversed(caches):
        dx, g = block_bwd(c, dx)
        grads = g + grads
    demb, dwpe = embed_bwd(wte, wpe, tokens, dx)
    return h @ wte.T, losses.sum(), [dwte + demb, dwpe, *grads, dlnf]


# --- cases -----------------------------------------------------------------

class Case:
    """One call. `outs` and `grads` are (name, array) in op_io's output order;
    `loss` is a scalar function of `params` whose gradient is `grads`."""

    def __init__(self, name, header, stdin, params, loss, outs, grads):
        self.name, self.header, self.stdin = name, header, stdin
        self.params, self.loss, self.outs, self.grads = params, loss, outs, grads


def block_shapes(d, f):
    return [(d,), (d, d), (d, d), (d, d), (d, d), (d,), (d, f), (f, d)]


def cases():
    rng = np.random.default_rng(5)

    def f32(*shape, scale=1.0):
        return (rng.standard_normal(shape) * scale).astype(np.float32).astype(np.float64)

    def block_params(d, f, scale):
        p = [f32(*s, scale=scale) for s in block_shapes(d, f)]
        p[0] += 1.0  # RMSNorm gains near 1
        p[5] += 1.0
        return p

    for n, t, d, h, v in [(2, 7, 12, 3, 13), (1, 17, 20, 4, 29), (3, 9, 8, 1, 259)]:
        tag, shape = "n%d t%d d%d h%d" % (n, t, d, h), (n, t, d)

        wte, wpe, tok, dx = f32(v, d), f32(t + 1, d), rng.integers(0, v, (n, t)), f32(*shape)
        yield Case("embed " + tag, (0, v, t + 1, d, 0, 0, 0, n, t), [wte, wpe, tok, dx], [wte, wpe],
                   lambda wte=wte, wpe=wpe, tok=tok, dx=dx: (embed(wte, wpe, tok) * dx).sum(),
                   [("x", embed(wte, wpe, tok))], list(zip(["dwte", "dwpe"], embed_bwd(wte, wpe, tok, dx))))

        g, x, dy = f32(d), f32(*shape), f32(*shape)
        y, c = rms(x, g)
        ddx, dg = rms_bwd(c, dy)
        yield Case("rmsnorm " + tag, (1, 0, 0, d, 0, 0, 0, n, t), [g, x, dy], [x, g],
                   lambda x=x, g=g, dy=dy: (rms(x, g)[0] * dy).sum(), [("y", y)], [("dx", ddx), ("dg", dg)])

        q, k, vv, do = f32(*shape), f32(*shape), f32(*shape), f32(*shape)
        o, c = attn(q, k, vv, h)
        yield Case("attention " + tag, (2, 0, 0, d, h, 0, 0, n, t), [q, k, vv, do], [q, k, vv],
                   lambda q=q, k=k, v=vv, do=do, h=h: (attn(q, k, v, h)[0] * do).sum(),
                   [("o", o)], list(zip(["dq", "dk", "dv"], attn_bwd(c, do))))

        x, dy = f32(*shape, scale=2.0), f32(*shape)
        y, c = gelu(x)
        yield Case("gelu " + tag, (3, 0, 0, d, 0, 0, 0, n, t), [x, dy], [x],
                   lambda x=x, dy=dy: (gelu(x)[0] * dy).sum(), [("y", y)], [("dx", gelu_bwd(c, dy))])

        wte, hid, tgt = f32(v, d, scale=0.5), f32(*shape), rng.integers(0, v, (n, t))
        losses, dwte, dh = head(wte, hid, tgt)
        yield Case("head %s v%d" % (tag, v), (4, v, 0, d, 0, 0, 0, n, t), [wte, hid, tgt], [wte, hid],
                   lambda wte=wte, hid=hid, tgt=tgt: head(wte, hid, tgt)[0].sum(),
                   [("logits", hid @ wte.T), ("losses", losses)], [("dwte", dwte), ("dh", dh)])

        f = 2 * d + 3
        p, x, dy = block_params(d, f, 0.4), f32(*shape), f32(*shape)
        y, c = block(p, x, h)
        ddx, dp = block_bwd(c, dy)
        yield Case("block " + tag, (5, 0, 0, d, h, 1, f, n, t), [*p, x, dy], [x, *p],
                   lambda x=x, p=p, dy=dy, h=h: (block(p, x, h)[0] * dy).sum(),
                   [("y", y)], [("dx", ddx), *zip(BLOCK_NAMES, dp)])

    # The fixed S_t and batch of the 2-layer tiny GPT.
    for v, ctx, d, h, f, n, t in [(11, 8, 8, 2, 16, 3, 6), (37, 17, 12, 3, 21, 2, 17)]:
        p = [f32(v, d, scale=0.3), f32(ctx, d, scale=0.3), *block_params(d, f, 0.3), *block_params(d, f, 0.3),
             f32(d, scale=0.3) + 1.0]
        tok, tgt = rng.integers(0, v, (n, t)), rng.integers(0, v, (n, t))
        logits, loss, grads = gpt(p, tok, tgt, h)
        names = ["wte", "wpe"] + ["b%d.%s" % (l, s) for l in range(2) for s in BLOCK_NAMES] + ["lnf"]
        yield Case("gpt 2-layer v%d t%d d%d h%d n%d" % (v, t, d, h, n), (6, v, ctx, d, h, 2, f, n, t),
                   [*p, tok, tgt], p, lambda p=p, tok=tok, tgt=tgt, h=h: gpt(p, tok, tgt, h)[1],
                   [("logits", logits), ("loss", np.array([loss]))], list(zip(names, grads)))


def gradcheck(case, eps=1e-5):
    """Relative error of the NumPy backward pass against finite differences."""
    fd, g = [], []
    assert len(case.params) == len(case.grads)
    for p, (name, grad) in zip(case.params, case.grads):
        assert p.shape == grad.shape, (case.name, name)
        for i in np.ndindex(p.shape):
            old = p[i]
            p[i] = old + eps
            up = case.loss()
            p[i] = old - eps
            down = case.loss()
            p[i] = old
            fd.append((up - down) / (2 * eps))
            g.append(grad[i])
    fd, g = np.array(fd), np.array(g)
    return np.linalg.norm(fd - g) / np.linalg.norm(g)


def build(features):
    args = ["cargo", "build", "--release", "-q", "-p", "theseus-bits", "--example", "op_io"]
    target = os.path.join(ROOT, "target")
    if features:
        target = os.path.join(target, "nc-mask")
        args += ["--features", features, "--target-dir", target]
    subprocess.run(args, cwd=ROOT, check=True)
    return os.path.join(target, "release", "examples", "op_io")


def rust(binary, case):
    words = [np.array(case.header, "<u4").tobytes()]
    for a in case.stdin:
        words.append(a.astype("<u4" if a.dtype.kind == "i" else "<f4").tobytes())
    out = subprocess.run([binary], input=b"".join(words), stdout=subprocess.PIPE, check=True).stdout
    flat, at, got = np.frombuffer(out, "<f4").astype(np.float64), 0, []
    for _, want in case.outs + case.grads:
        got.append(flat[at:at + want.size].reshape(want.shape))
        at += want.size
    assert at == flat.size, "%s: %d values, expected %d" % (case.name, flat.size, at)
    return got


def compare(binary, todo, check_fd):
    """Returns the names of the failing cases and the worst relative error."""
    failed, worst = [], 0.0
    for case in todo:
        # The loss closures hold the parameters by reference, so finite differences run last.
        errs = {name: np.abs(got - want).max() / max(np.abs(want).max(), 1e-30)
                for (name, want), got in zip(case.outs + case.grads, rust(binary, case))}
        name, err = max(errs.items(), key=lambda kv: kv[1])
        rel = gradcheck(case) if check_fd else 0.0
        ok = err <= RTOL and rel <= GRADCHECK_TOL
        worst = max(worst, err)
        if not ok:
            failed.append(case.name)
        print("%-34s max rel=%.3e (%s)%s %s" % (case.name, err, name,
              " gradcheck=%.3e" % rel if check_fd else "", "OK" if ok else "FAIL"))
    return failed, worst


def future_token(features):
    args = ["cargo", "test", "--release", "-q", "-p", "theseus-bits", "--test", "future_token"]
    if features:
        args += ["--features", features, "--target-dir", os.path.join(ROOT, "target", "nc-mask")]
    return subprocess.run(args, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def main():
    todo = list(cases())
    if sys.argv[1:] == ["nc"]:
        normal, injected = future_token(None), future_token(MASK)
        leak = [l for l in injected.stdout.splitlines() if "future token leaked" in l]
        print("future-token test, normal build: exit %d" % normal.returncode)
        print("future-token test, %s build: exit %d, %s" % (MASK, injected.returncode, leak))
        failed, _ = compare(build(MASK), todo, check_fd=False)
        print("O3 on the %s build rejects %d cases: %s" % (MASK, len(failed), failed))
        # Every case that runs attention must be rejected, and no other.
        expected = [c.name for c in todo if c.name.split()[0] in ("attention", "block", "gpt")]
        ok = normal.returncode == 0 and injected.returncode != 0 and bool(leak) and failed == expected
        print("NC mask-off-by-one:", "DETECTED" if ok else "FAIL")
        return 0 if ok else 1
    failed, worst = compare(build(None), todo, check_fd=True)
    print("OBSERVED max rel=%.3e; tolerance %g; %d cases, %d failing" % (worst, RTOL, len(todo), len(failed)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
