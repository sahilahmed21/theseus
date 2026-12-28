#!/usr/bin/env python3
"""O3: recompute steps in float64 NumPy and compare with the committed state.

    oracle_f64.py RUN --data FILE [--t 0,1,62,63,299]

RUN must still hold the state objects of those steps and their successors:
train it with `theseus run ... --keep-all-objects`. Also checks the MLP
backward pass against central finite differences (TESTING 1) and, for the GPT
(tools/oracle_gpt.py, whose ops are checked there element by element), the
directional derivative along the gradient.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

import oracle_gpt
from check import f32, read, size, tensors_of
from plan import shard_ids

BIN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "target/release/theseus")

# Calibrated at M2: 10x the maximum |a - b| observed on theta over the golden
# run at t in {0, 1, 62, 63, 299}; see OBSERVED in the output.
ATOL = 3.0e-7
# Calibrated at M5b the same way, on the GPT golden run at t in {0, 1, 2}. The
# maximum is at t = 0, where AdamW is close to sign(g) and magnifies the f32
# error of near-zero elements. Because that bound is loose, loss and gnorm must
# also agree to SCALAR_RTOL (observed below 2e-7).
GPT_ATOL = 3.4e-5
SCALAR_RTOL = 1e-5
RTOL = 0.0
GRADCHECK_TOL = 1e-6


MLP = tensors_of({"kind": "mlp"})


def split(flat, tensors=MLP):
    out, at = [], 0
    for _, shape in tensors:
        n = int(np.prod(shape))
        out.append(flat[at:at + n].reshape(shape))
        at += n
    return out


def loss_grad(theta, x, y):
    """Loss summed over the batch and its gradient."""
    w1, b1, w2, b2 = split(theta)
    h = np.tanh(x @ w1 + b1)
    z = h @ w2 + b2
    z = z - z.max(axis=1, keepdims=True)
    logsum = np.log(np.exp(z).sum(axis=1))
    rows = np.arange(len(y))
    loss = (logsum - z[rows, y]).sum()
    dz = np.exp(z - logsum[:, None])
    dz[rows, y] -= 1
    dh = (dz @ w2.T) * (1 - h * h)
    return loss, np.concatenate([(x.T @ dh).ravel(), dh.sum(0), (h.T @ dz).ravel(), dz.sum(0)])


def gradcheck(theta, x, y, eps=1e-5):
    _, g = loss_grad(theta, x, y)
    fd = np.empty_like(g)
    for i in range(theta.size):
        old = theta[i]
        theta[i] = old + eps
        up = loss_grad(theta, x, y)[0]
        theta[i] = old - eps
        fd[i] = (up - loss_grad(theta, x, y)[0]) / (2 * eps)
        theta[i] = old
    return np.linalg.norm(fd - g) / np.linalg.norm(g)


def gpt_loss_grad(model):
    tensors = tensors_of(model)

    def loss_grad(theta, x, y):
        _, loss, grads = oracle_gpt.gpt(split(theta, tensors), x, y, model["heads"])
        return loss, np.concatenate([g.ravel() for g in grads])

    return loss_grad


def directional(loss_grad, theta, x, y, grad, eps=1e-5):
    """Relative error of |grad| against a central difference along grad."""
    d = grad / np.linalg.norm(grad)
    fd = (loss_grad(theta + eps * d, x, y)[0] - loss_grad(theta - eps * d, x, y)[0]) / (2 * eps)
    return abs(fd - np.linalg.norm(grad)) / np.linalg.norm(grad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--data", required=True)
    ap.add_argument("--t", default="0,1,62,63,299")
    a = ap.parse_args()
    g = json.loads(read(os.path.join(a.run, "genesis.json")))
    o = {k: f32(v) for k, v in g["opt"].items() if k != "warmup"}
    model = g["model"]
    n_params = size(tensors_of(model))
    if model["kind"] == "gpt":
        raw = np.frombuffer(read(a.data), np.uint8).reshape(-1, model["ctx"] + 1).astype(np.int64)
        records, atol = {"x": raw[:, :-1], "y": raw[:, 1:]}, GPT_ATOL
        fn, kind = gpt_loss_grad(model), np.int64
    else:
        records = np.frombuffer(read(a.data), dtype=[("x", "<f4", 32), ("y", "<u4")])
        fn, kind, atol = loss_grad, np.float64, ATOL

    def commit(t):
        return json.loads(read(os.path.join(a.run, "commits", "%010d.json" % t)))

    def state(c):
        path = os.path.join(a.run, "objects", c["state"]["object"])
        if os.path.exists(path):
            blob = read(path)
        else:  # between snapshots: replayed by the binary, checked against the commit
            with tempfile.TemporaryDirectory() as tmp:
                out = os.path.join(tmp, "state")
                subprocess.run([BIN, "trace", a.run, "--data", a.data, "--t", str(c["t"]), "--shard", "0",
                                "--dump-state", out], check=True, stdout=subprocess.DEVNULL)
                blob = read(out)
            assert hashlib.sha256(blob).hexdigest() == c["state"]["object"], "replayed S_%d" % c["t"]
        return np.frombuffer(blob, "<f4").astype(np.float64).reshape(3, n_params)

    ok, worst, worst_loss = True, 0.0, 0.0
    for t in map(int, a.t.split(",")):
        before, after = commit(t), commit(t + 1)
        theta, m, v = state(before)
        ids = [i for s in range(g["shards"])
               for i in shard_ids(int(g["seed"]), g["data"]["records"], g["batch"], g["shards"], t, s)]
        x, y = records["x"][ids].astype(kind), records["y"][ids].astype(np.int64)
        loss, grad = fn(theta.copy(), x, y)
        rel = gradcheck(theta.copy(), x, y) if model["kind"] == "mlp" else directional(fn, theta, x, y, grad)
        grad /= y.size
        gnorm = np.linalg.norm(grad)
        if gnorm > o["clip"]:
            grad *= o["clip"] / (gnorm + 1e-6)
        T, warm = g["steps"], g["opt"]["warmup"]
        lr = o["lr"] * ((t + 1) / warm if t < warm else (T - t) / (T - warm))
        m1 = o["beta1"] * m + o["c1"] * grad
        v1 = o["beta2"] * v + o["c2"] * grad * grad
        p1 = f32(before["opt"]["p1"]) * o["beta1"]
        p2 = f32(before["opt"]["p2"]) * o["beta2"]
        u = (m1 / (1 - p1)) / (np.sqrt(v1 / (1 - p2)) + o["eps"])
        mine = theta - lr * (u + o["wd"] * theta)
        theirs = state(after)[0]
        err = np.abs(theirs - mine)
        within = bool((err <= atol + RTOL * np.abs(mine)).all())
        loss_err = abs(f32(after["step"]["loss_sum"]) - loss) / loss
        good = within and rel <= GRADCHECK_TOL
        good &= max(loss_err, abs(f32(after["step"]["gnorm"]) - gnorm) / gnorm) <= SCALAR_RTOL
        ok &= good
        worst, worst_loss = max(worst, err.max()), max(worst_loss, loss_err)
        print("t=%-3d theta max|a-b|=%.3e loss rel=%.3e gnorm=%.6f/%.6f gradcheck=%.3e %s"
              % (t, err.max(), loss_err, f32(after["step"]["gnorm"]), gnorm, rel,
                 "OK" if good else "FAIL"))
    print("OBSERVED max theta |a-b|=%.3e, max loss rel=%.3e; tolerance %g + %g*|b|" % (worst, worst_loss, atol, RTOL))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
