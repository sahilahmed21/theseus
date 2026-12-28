#!/usr/bin/env python3
"""PLAN M6 item 2 (TESTING 8): cost of exactness on the tiny GPT.

    cost.py            measure, then render
    cost.py render     render design/cost_of_exactness.html from the recorded numbers
    cost.py cadence    --snapshot-every 1, 8, 32 and --dual-exec, 4 workers; prints a table
                       and writes target/m6/cadence.json

Pinned to the P-cores, 5 repetitions, median and IQR. Raw samples go to
research/results/cost_of_exactness.json. Run it on an otherwise idle machine.
"""
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import time

os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"  # before NumPy loads
# OpenBLAS 0.3.23 does not know this CPU and falls back to SSE (Prescott) kernels, about 3x slower.
os.environ.setdefault("OPENBLAS_CORETYPE", "HASWELL")

import chaos

ROOT = chaos.ROOT
DATA = os.path.join(ROOT, "research/results/cost_of_exactness.json")
HTML = os.path.join(ROOT, "design/cost_of_exactness.html")
PCORES = {0, 1, 2, 3}  # lscpu -e: the two 5.2 GHz cores and their SMT siblings
REPS = 5
CONFIGS = [(label, mode, kernel, threads) for label, mode, kernel, threads in (
    ("scalar, 1 thread", None, "scalar", 1), ("scalar, 4 threads", None, "scalar", 4),
    ("AVX2, 1 thread", None, "avx2", 1), ("AVX2, 4 threads", None, "avx2", 4),
    ("AVX2, 1 worker process", 1, "avx2", 1), ("AVX2, 4 worker processes", 4, "avx2", 1))]


def one(lab, i, rep, mode, kernel, threads):
    run = chaos.prepared(lab, "cost-%d-%d" % (i, rep))
    argv = lab.argv(run, kernel=kernel, threads=threads, workers=mode)
    os.sync()  # commit time is fsync-bound: start every sample with no dirty pages
    time.sleep(3)
    load = os.getloadavg()[0]
    chaos.ok(chaos.sh(argv))
    steps = re.findall(r'"step_ms":([0-9.]+),"commit_ms":([0-9.]+)', chaos.events(run))
    assert len(steps) == chaos.SLICE["steps"] and chaos.head(run) == lab.head
    step, commit = [[float(x) for x in c] for c in zip(*steps)]
    chaos.ok(chaos.sh(argv))  # rerun of a finished run: recovery over the full chain
    recovery = float(re.findall(r'"recovery_ms":([0-9.]+)', chaos.events(run))[-1])
    shutil.rmtree(run)
    return {"step_ms": statistics.median(step), "commit_ms": statistics.median(commit),
            "commit_share": statistics.median(c / s for s, c in zip(step, commit)),
            "recovery_ms": recovery, "load1": load}


def gemm():
    import numpy as np

    subprocess.run(["cargo", "build", "--release", "-q", "-p", "theseus", "--example", "gemm_bench"], cwd=ROOT, check=True)
    bench = os.path.join(ROOT, "target/release/examples/gemm_bench")
    n = 1024
    rng = np.random.default_rng(1)
    a, b = (rng.random((n, n), np.float32) for _ in range(2))
    ours, theirs = [], []
    for _ in range(REPS):
        ours.append(float(subprocess.run([bench], check=True, stdout=subprocess.PIPE).stdout))
        best = float("inf")
        for _ in range(5):
            started = time.perf_counter()
            a @ b
            best = min(best, time.perf_counter() - started)
        theirs.append(2 * n ** 3 / best / 1e9)
    with open("/proc/self/maps") as f:
        blas = sorted({line.split()[-1] for line in f if "blas" in line.lower() and ".so" in line})
    return {"theseus packed AVX2": ours, "OpenBLAS (AVX2)": theirs}, blas


def measure():
    os.sched_setaffinity(0, PCORES)
    chaos.SLICE.clear()
    chaos.SLICE.update(json.load(open(os.path.join(ROOT, "tools/gpt.json"))))
    lab = chaos.Lab(os.path.join(ROOT, "target/m6/cost"), "gpt")
    before = os.getloadavg()
    gflops, blas = gemm()
    samples = {c[0]: [] for c in CONFIGS}
    for rep in range(REPS):  # shuffled each round: a fixed order biased commit time by disk state
        for i, (label, *config) in random.Random(rep).sample(list(enumerate(CONFIGS)), len(CONFIGS)):
            samples[label].append(one(lab, i, rep, *config))
            print("cost: rep %d %-26s %s" % (rep, label, samples[label][-1]), flush=True)
    with open("/proc/cpuinfo") as f:
        cpu = next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
    os.makedirs(os.path.dirname(DATA), exist_ok=True)
    with open(DATA, "w") as f:
        json.dump({"date": time.strftime("%Y-%m-%d"), "cpu": cpu, "pinned_cpus": sorted(PCORES), "reps": REPS,
                   "load_before": before, "load_after": os.getloadavg(), "blas": blas, "golden": lab.head,
                   "steps": samples, "gemm_gflops": gflops}, f, indent=1)


CADENCE = [(k, dual) for k in (1, 8, 32) for dual in (False, True)]


def cadence():
    """Commit time is averaged over all steps (sum over sum): with k > 1 a per-step
    median would show only the steps that write no state object."""
    os.sched_setaffinity(0, PCORES)
    chaos.SLICE.clear()
    chaos.SLICE.update(json.load(open(os.path.join(ROOT, "tools/gpt.json"))))
    lab = chaos.Lab(os.path.join(ROOT, "target/m6/cadence"), "gpt")
    print("cadence: golden %s" % lab.head, flush=True)
    samples = {c: [] for c in CADENCE}
    for rep in range(REPS):
        for k, dual in random.Random(rep).sample(CADENCE, len(CADENCE)):
            lab.physical(k, dual)
            run = chaos.prepared(lab, "cad-%d-%d-%d" % (k, dual, rep))
            os.sync()
            time.sleep(3)
            load = os.getloadavg()[0]
            chaos.ok(chaos.sh(lab.argv(run, workers=4)))
            steps = re.findall(r'"step_ms":([0-9.]+),"commit_ms":([0-9.]+)', chaos.events(run))
            assert len(steps) == chaos.SLICE["steps"] and chaos.head(run) == lab.head
            step, commit = [[float(x) for x in c] for c in zip(*steps)]
            shutil.rmtree(run)
            samples[k, dual].append({"commit_share": sum(commit) / sum(step), "step_ms": statistics.mean(step),
                                     "commit_ms": statistics.mean(commit), "load1": load})
            print("cadence: rep %d k=%-2d dual=%-5s %s" % (rep, k, dual, samples[k, dual][-1]), flush=True)
    with open(os.path.join(ROOT, "target/m6/cadence.json"), "w") as f:
        json.dump({"date": time.strftime("%Y-%m-%d"), "golden": lab.head,
                   "samples": {"k=%d dual=%s" % c: v for c, v in samples.items()}}, f, indent=1)
    print("%-4s %-5s %-28s %-28s %s" % ("k", "dual", "commit/step % (IQR)", "mean step ms (IQR)", "mean commit ms (IQR)"))
    for (k, dual), v in samples.items():
        cells = ["%.4g (%.4g to %.4g)" % mid_iqr([s[key] * scale for s in v])
                 for key, scale in (("commit_share", 100), ("step_ms", 1), ("commit_ms", 1))]
        print("%-4d %-5s %-28s %-28s %s" % (k, dual, *cells))


def mid_iqr(values):
    q = statistics.quantiles(values, n=4, method="inclusive")
    return statistics.median(values), q[0], q[2]


def bars(title, unit, rows, mark=None):
    """One horizontal bar panel: rows of (label, samples); whiskers are the IQR."""
    stats = [(label, *mid_iqr(v)) for label, v in rows]
    top = max([s[3] for s in stats] + ([mark * 1.1] if mark else [])) * 1.18
    left, width, pitch = 210, 450, 30
    x = lambda v: left + width * v / top
    height = pitch * len(stats) + 46
    out = ['<h2>%s</h2><svg viewBox="0 0 760 %d" role="img" aria-label="%s (%s)">' % (title, height, title, unit)]
    step = 10 ** math.floor(math.log10(top / 5))
    step *= next(m for m in (1, 2, 5, 10) if top / (step * m) <= 5)
    for k in range(int(top / step) + 1):
        v = step * k
        out.append('<line class="grid" x1="%.1f" y1="4" x2="%.1f" y2="%d"/><text class="tick" x="%.1f" y="%d">%.4g</text>'
                   % (x(v), x(v), height - 40, x(v), height - 24, v))
    for i, (label, mid, lo, hi) in enumerate(stats):
        y = 6 + i * pitch
        w = max(x(mid) - left, 1)
        r = min(4, w)
        out.append('<g><title>%s: median %.4g %s, IQR %.4g to %.4g</title><text class="name" x="%d" y="%d">%s</text>'
                   % (label, mid, unit, lo, hi, left - 8, y + 14, label))
        out.append('<path class="bar" d="M%d %dh%.1fa%.1f %.1f 0 0 1 %.1f %.1fv%.1fa%.1f %.1f 0 0 1 -%.1f %.1fh-%.1fz"/>'
                   % (left, y, w - r, r, r, r, r, 20 - 2 * r, r, r, r, r, w - r))
        out.append('<path class="iqr" d="M%.1f %dH%.1fM%.1f %dv10M%.1f %dv10"/>'
                   % (x(lo), y + 10, x(hi), x(lo), y + 5, x(hi), y + 5))
        out.append('<text class="value" x="%.1f" y="%d">%.4g</text></g>' % (x(max(hi, mid)) + 7, y + 14, mid))
    if mark:
        out.append('<line class="mark" x1="%.1f" y1="2" x2="%.1f" y2="%d"/>' % (x(mark), x(mark), height - 40))
    out.append('<text class="axis" x="%d" y="%d">%s</text></svg>' % (left, height - 8, unit))
    return "".join(out)


def render():
    d = json.load(open(DATA))
    of = lambda key, scale=1: [(label, [s[key] * scale for s in v]) for label, v in d["steps"].items()]
    panels = (bars("Step time", "ms per training step", of("step_ms"))
              + bars("Commit overhead", "commit_ms / step_ms, % (dashed line: H-E limit of 5%)", of("commit_share", 100), 5)
              + bars("Commit time", "ms per commit", of("commit_ms"))
              + bars("Recovery time", "ms to recover a finished 40-step run", of("recovery_ms"))
              + bars("Matrix multiply, 1024 x 1024 f32, 1 thread", "GFLOP/s (higher is faster)",
                     list(d["gemm_gflops"].items())))
    metrics = (("step_ms", 1, "step ms"), ("commit_ms", 1, "commit ms"), ("commit_share", 100, "commit %"),
               ("recovery_ms", 1, "recovery ms"))
    cell = lambda values: "%.4g (%.4g to %.4g)" % mid_iqr(values)
    table = "".join("<tr><th>%s</th>%s</tr>" % (label, "".join(
        "<td>%s</td>" % cell([s[key] * k for s in v]) for key, k, _ in metrics)) for label, v in d["steps"].items())
    table += "".join('<tr><th>%s, GEMM GFLOP/s</th><td colspan="4">%s</td></tr>' % (label, cell(v))
                     for label, v in d["gemm_gflops"].items())
    loads = [s["load1"] for v in d["steps"].values() for s in v]
    page = """<!DOCTYPE html>
<html lang="en-GB"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Theseus: cost of exactness</title><style>
:root{color-scheme:light dark;--surface:#fcfcfb;--ink:#0b0b0b;--muted:#52514e;--grid:#e1e0d9;--bar:#2a78d6}
@media(prefers-color-scheme:dark){:root{--surface:#1a1a19;--ink:#fff;--muted:#c3c2b7;--grid:#2c2c2a;--bar:#3987e5}}
body{background:var(--surface);color:var(--ink);font:14px/1.5 system-ui,sans-serif;max-width:780px;margin:24px auto;padding:0 16px}
svg{width:100%%;height:auto}.bar{fill:var(--bar)}.grid{stroke:var(--grid)}.iqr{stroke:var(--ink);stroke-width:1.5;fill:none}
.mark{stroke:var(--ink);stroke-width:1.5;stroke-dasharray:4 3}text{fill:var(--muted);font-size:12px}
.name{text-anchor:end;fill:var(--ink)}.tick{text-anchor:middle}.value{fill:var(--ink)}
.note{color:var(--muted)}table{border-collapse:collapse;width:100%%;font-variant-numeric:tabular-nums}
th,td{border:1px solid var(--grid);padding:4px 6px;text-align:left;font-weight:400}div.scroll{overflow-x:auto}
</style></head><body>
<h1>Theseus: cost of exactness, tiny GPT</h1>
<p class="note">%(cpu)s. Pinned to CPUs %(cpus)s (2 P-cores with SMT, so "4 threads" means 4 hardware threads on 2 cores).
%(reps)d repetitions; bars are medians, whiskers the interquartile range. Each step-time repetition is the median over 40 steps.
Configurations run in a shuffled order each round, after a sync. Commit and recovery time are disk-bound and vary by
several times between sessions on this laptop: do not compare kernels on them. Measured %(date)s. 1-minute load average during the samples %(lo).1f to %(hi).1f (a shared laptop, not an idle benchmark host).</p>
%(panels)s
<h2>Table</h2><div class="scroll"><table><tr><th>variant</th><th>step ms</th><th>commit ms</th><th>commit %%</th><th>recovery ms</th></tr>%(table)s</table></div>
<p class="note">Cells are median (IQR). BLAS: %(blas)s, with OPENBLAS_CORETYPE=HASWELL; left to itself it picks SSE kernels
on this CPU and runs about 3 times slower.</p>
<h2>Not measured</h2><ul>
<li>PyTorch CPU: not installed.</li>
<li>A training step on OpenBLAS or PyTorch: only the matrix multiply is compared, so the whole-step cost of exactness
against a non-deterministic trainer is unknown.</li>
<li>No commit at all. Snapshot cadence k &gt; 1 is measured by <code>cost.py cadence</code>, not on this page.</li>
<li>A relaxed (order-free) kernel variant: none exists.</li></ul>
</body></html>
""" % {"cpu": d["cpu"], "cpus": ",".join(map(str, d["pinned_cpus"])), "reps": d["reps"], "date": d["date"],
       "lo": min(loads), "hi": max(loads), "panels": panels, "table": table, "blas": ", ".join(os.path.basename(b) for b in d["blas"])}
    with open(HTML, "w") as f:
        f.write(page)
    print("wrote %s" % HTML)


if __name__ == "__main__":
    if sys.argv[1:] == ["cadence"]:
        cadence()
        sys.exit()
    if sys.argv[1:] != ["render"]:
        measure()
    render()
