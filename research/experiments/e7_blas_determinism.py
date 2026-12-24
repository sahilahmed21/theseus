"""E7 (roadmap V1): is a logical-shard gradient bitwise identical across separate
processes with different BLAS thread counts? And across microbatch splits?

Hypotheses
  H11  Same binary, same shapes, different thread counts -> GEMM may differ
       (threaded GEMM can split the K dimension).
  H13  Different CPU kernel families (OPENBLAS_CORETYPE, a stand-in for
       heterogeneous hardware) change bits.
  H12  Splitting a logical shard into microbatches and summing changes bits, so
       the logical shard must be the atomic unit of computation.

Run: python3 -I research/experiments/e7_blas_determinism.py
"""
import hashlib
import os
import subprocess
import sys

CHILD = r"""
import hashlib, numpy as np
r = np.random.default_rng(0)
out = []
for (m, k, n) in [(64, 32, 256), (256, 4096, 256), (1024, 1024, 1024), (4096, 512, 64)]:
    a = r.standard_normal((m, k)).astype(np.float32)
    b = r.standard_normal((k, n)).astype(np.float32)
    out.append(hashlib.sha256((a @ b).tobytes()).hexdigest()[:12])
    # weight-gradient shape: x.T @ dz, reduction over the batch dimension
    out.append(hashlib.sha256((a.T @ r.standard_normal((m, 64)).astype(np.float32)).tobytes()).hexdigest()[:12])
print(" ".join(out))
"""


def run(threads, coretype=None):
    env = {k: v for k, v in os.environ.items()}
    if coretype:
        env["OPENBLAS_CORETYPE"] = coretype  # force a different OpenBLAS kernel family
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env[var] = str(threads)
    return subprocess.run([sys.executable, "-I", "-c", CHILD], env=env, capture_output=True, text=True, check=True).stdout.split()


def main():
    import numpy as np
    cfg = np.show_config(mode="dicts") if "mode" in np.show_config.__code__.co_varnames else {}
    blas = cfg.get("Build Dependencies", {}).get("blas", {}) if cfg else {}
    print(f"numpy {np.__version__}, BLAS: {blas.get('name', '?')} {blas.get('version', '')}")
    base = run(1)
    for t in (1, 2, 4, 8, 14):
        h = run(t)
        diff = [i for i, (x, y) in enumerate(zip(base, h)) if x != y]
        print(f"H11: threads={t:2d}: {len(h) - len(diff)}/{len(h)} products bitwise equal to threads=1 (differ: {diff})")
    for ct in ("Prescott", "Nehalem", "Sandybridge", "Haswell", "SkylakeX", "Zen"):
        try:
            h = run(1, ct)
        except subprocess.CalledProcessError:
            print(f"H13: coretype={ct}: not runnable on this CPU"); continue
        diff = [i for i, (x, y) in enumerate(zip(base, h)) if x != y]
        print(f"H13: OPENBLAS_CORETYPE={ct:11s}: {len(h) - len(diff)}/{len(h)} products bitwise equal to default")
    r = np.random.default_rng(1)
    x = r.standard_normal((32, 4096)).astype(np.float32)
    dz = r.standard_normal((32, 256)).astype(np.float32)
    whole = x.T @ dz
    split = x[:16].T @ dz[:16] + x[16:].T @ dz[16:]
    print(f"H12: 32-row shard vs 2x16-row microbatches summed: {np.count_nonzero(whole != split) / whole.size:.2%} elements differ")


if __name__ == "__main__":
    main()
