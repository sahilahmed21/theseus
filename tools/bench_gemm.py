#!/usr/bin/env python3
"""PLAN M5 acceptance 4: packed GEMM against NumPy's linked BLAS, one thread,
1024^3 sgemm, best of 5. Measured, not gated."""
import os
import subprocess
import sys
import time

os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"  # before NumPy loads

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    n = 1024
    rng = np.random.default_rng(1)
    a, b = (rng.random((n, n), np.float32) for _ in range(2))
    best = float("inf")
    for _ in range(5):
        started = time.perf_counter()
        a @ b
        best = min(best, time.perf_counter() - started)
    theirs = 2 * n ** 3 / best / 1e9
    ours = float(subprocess.run(["cargo", "run", "--release", "-q", "-p", "theseus", "--example", "gemm_bench"],
                                cwd=ROOT, check=True, stdout=subprocess.PIPE).stdout)
    with open("/proc/self/maps") as f:
        blas = sorted({line.split()[-1] for line in f if "blas" in line.lower() and ".so" in line})
    print("NumPy BLAS: %s" % ", ".join(blas))
    print("sgemm 1024^3, 1 thread: theseus packed %.1f GFLOP/s, NumPy %.1f GFLOP/s, ratio %.2f" % (ours, theirs, ours / theirs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
