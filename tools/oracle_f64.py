#!/usr/bin/env python3
"""O3: recompute steps in float64 NumPy and compare with the committed state.

    oracle_f64.py RUN --data FILE [--t 0,1,62,63,299]

RUN must still hold the state objects of those steps and their successors:
train it with `theseus run ... --keep-all-objects`. Also checks this file's own
backward pass against central finite differences (TESTING 1).
"""
import argparse
import json
import os
import sys

import numpy as np

from check import N_PARAMS, TENSORS, f32, read
from plan import shard_ids

# Calibrated at M2: 10x the maximum |a - b| observed on theta over the golden
# run at t in {0, 1, 62, 63, 299}; see OBSERVED in the output.
ATOL = 3.0e-7
RTOL = 0.0
GRADCHECK_TOL = 1e-6


def split(flat):
    out, at = [], 0
    for _, shape in TENSORS:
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--data", required=True)
    ap.add_argument("--t", default="0,1,62,63,299")
    a = ap.parse_args()
    g = json.loads(read(os.path.join(a.run, "genesis.json")))
    o = {k: f32(v) for k, v in g["opt"].items() if k != "warmup"}
    records = np.frombuffer(read(a.data), dtype=[("x", "<f4", 32), ("y", "<u4")])

    def commit(t):
        return json.loads(read(os.path.join(a.run, "commits", "%010d.json" % t)))

    def state(c):
        blob = read(os.path.join(a.run, "objects", c["state"]["object"]))
        return np.frombuffer(blob, "<f4").astype(np.float64).reshape(3, N_PARAMS)

    ok, worst, worst_loss = True, 0.0, 0.0
    for t in map(int, a.t.split(",")):
        before, after = commit(t), commit(t + 1)
        theta, m, v = state(before)
        ids = [i for s in range(g["shards"])
               for i in shard_ids(int(g["seed"]), len(records), g["batch"], g["shards"], t, s)]
        x, y = records["x"][ids].astype(np.float64), records["y"][ids].astype(np.int64)
        loss, grad = loss_grad(theta.copy(), x, y)
        grad /= len(ids)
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
        within = bool((err <= ATOL + RTOL * np.abs(mine)).all())
        loss_err = abs(f32(after["step"]["loss_sum"]) - loss) / loss
        rel = gradcheck(theta.copy(), x, y)
        ok &= within and rel <= GRADCHECK_TOL
        worst, worst_loss = max(worst, err.max()), max(worst_loss, loss_err)
        print("t=%-3d theta max|a-b|=%.3e loss rel=%.3e gnorm=%.6f/%.6f gradcheck=%.3e %s"
              % (t, err.max(), loss_err, f32(after["step"]["gnorm"]), gnorm, rel,
                 "OK" if within and rel <= GRADCHECK_TOL else "FAIL"))
    print("OBSERVED max theta |a-b|=%.3e, max loss rel=%.3e; tolerance %g + %g*|b|" % (worst, worst_loss, ATOL, RTOL))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
