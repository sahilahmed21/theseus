"""M1 (merge study): resolve the Theseus/Einstein disagreement on whether CPU BLAS
is thread-, kernel- and batch-invariant.

Einstein F1 said "OpenBLAS sgemm is invariant". It ran /usr/bin/python3, whose
numpy links netlib reference BLAS (single-threaded), so OPENBLAS_* env vars were
no-ops. This script must be run with a numpy that really uses OpenBLAS
(e.g. a venv with numpy>=2 wheels, which bundle scipy-openblas).

H1  threads 1 vs T change bits for some of 11 GEMM shapes.
H2  OPENBLAS_CORETYPE (kernel family) changes bits.
H3  row 0 of A[:M] @ B depends on M (batch invariance broken) under real OpenBLAS.

Run: <venv>/bin/python -I research/experiments/m1_openblas_variance.py
"""
import os
import subprocess
import sys

SHAPES = [(1, 4096, 4096), (8, 288, 288), (16, 768, 288), (64, 64, 64), (64, 4096, 256),
          (128, 128, 128), (256, 256, 256), (512, 512, 512), (1024, 1024, 1024),
          (256, 11008, 4096), (4096, 512, 64)]

CHILD = r"""
import hashlib, sys, numpy as np
shapes = eval(sys.argv[1])
out = []
for (m, k, n) in shapes:
    r = np.random.default_rng(m * 7 + k * 3 + n)
    a = r.standard_normal((m, k)).astype(np.float32)
    b = r.standard_normal((k, n)).astype(np.float32)
    out.append(hashlib.sha256((a @ b).tobytes()).hexdigest()[:10])
# H3: batch invariance of row 0, K=N=1024
r = np.random.default_rng(9)
A = r.standard_normal((512, 1024)).astype(np.float32); B = r.standard_normal((1024, 1024)).astype(np.float32)
full = (A @ B)[0]
bad = [M for M in (1, 2, 3, 4, 7, 8, 16, 31, 64, 100, 256) if not np.array_equal((A[:M] @ B)[0], full)]
out.append("batch_M_differing_from_512=" + (",".join(map(str, bad)) or "none"))
print(" ".join(out))
"""


def run(threads, coretype=None):
    env = dict(os.environ)
    if coretype:
        env["OPENBLAS_CORETYPE"] = coretype
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        env[var] = str(threads)
    p = subprocess.run([sys.executable, "-I", "-c", CHILD, repr(SHAPES)], env=env, capture_output=True, text=True)
    return p.stdout.split() if p.returncode == 0 else None


def main():
    import numpy as np
    blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
    print(f"numpy {np.__version__}, BLAS {blas.get('name')} {blas.get('version')}, cpu threads {os.cpu_count()}")
    assert "openblas" in str(blas.get("name")).lower(), "this probe needs a numpy linked to OpenBLAS"
    base = run(1)
    print(f"threads=1: {base[-1]}")
    for t in (2, 4, 8, 14):
        h = run(t)
        d = sum(x != y for x, y in zip(base[:-1], h[:-1]))
        print(f"H1 threads={t:2d}: {d}/11 shapes differ from threads=1; {h[-1]}")
    for ct in ("Prescott", "Nehalem", "Sandybridge", "Haswell", "Zen", "SkylakeX", "Cooperlake", "SapphireRapids"):
        h = run(1, ct)
        if h is None:
            print(f"H2 coretype={ct}: not runnable"); continue
        d = sum(x != y for x, y in zip(base[:-1], h[:-1]))
        print(f"H2 coretype={ct:14s}: {d}/11 shapes differ from default (threads=1); {h[-1]}")


if __name__ == "__main__":
    main()
