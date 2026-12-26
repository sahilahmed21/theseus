#!/usr/bin/env python3
"""PLAN M6 item 1: the full demo on the GPT, N times, resumable.

    m6.py [--runs N]     run every seed in 1..N that has no result yet
    m6.py --report       summarise target/m6/results.jsonl

One run: 4 worker processes, W 4 -> 2 -> 8, kernel switch scalar -> avx2, random
kill -9 of workers and coordinator (the M5b campaign's event mix plus at least one
of each) and SIGSTOP/CONT. Pass: every commit and the head equal golden, check.py
OK, side effects complete, the whole schedule applied.

An event is placed at a random step, not a random wall time, so that the number of
kills delivered does not depend on how loaded the machine is.
"""
import argparse
import collections
import concurrent.futures as cf
import hashlib
import json
import math
import os
import random
import re
import shutil
import signal
import sys
import time

import chaos

GOLDEN = "9935e521306793951160cf8fc5fbe3877180b34b92e016b0b9810f43c4f181fc"
OUT = os.path.join(chaos.ROOT, "target/m6")
RESULTS = os.path.join(OUT, "results.jsonl")
WIDTH = 3  # as the M5b campaign
CHANGES = [(7, 2, "scalar"), (16, 8, "scalar"), (20, 8, "avx2")]  # (after step, W, kernel); M5b's steps
APPLIED = [(4, "scalar"), (2, "scalar"), (8, "scalar"), (8, "avx2")]


def one(lab, seed):
    rng = random.Random(600000 + seed)
    steps = chaos.SLICE["steps"]
    # The M5b mix (1..5 events, same weights), plus one certain worker and coordinator kill.
    kinds = rng.choices(("worker", "coordinator", "all", "stop"), (40, 30, 10, 20), k=rng.randint(1, 5))
    todo = sorted((rng.randrange(steps), rng.random(), kind) for kind in [*kinds, "worker", "coordinator"])
    run = chaos.prepared(lab, "d-%d" % seed)
    log = run + ".hits"
    env = {"THESEUS_FP_COUNT": "1", "THESEUS_FP_LOG": log}
    chaos.control(run, [("scalar", 1)] * 4, "scalar")
    changes = list(CHANGES)
    seen, wake = collections.Counter(), []
    p = lab.start(run, env=env, workers=4, kernel="scalar")
    started = ref = time.monotonic()
    head, interval = 0, 1.0
    try:
        while p.poll() != 0:
            if p.returncode is not None:
                assert p.returncode == -9, "exit %d: %s" % (p.returncode, open(run + ".stderr").read()[-600:])
                p = lab.start(run, env=env, workers=4, kernel="scalar")
            now = time.monotonic()
            assert now - started < 1800, "hang"
            t = chaos.head_t(run)
            if t != head:
                head, interval, ref = t, now - ref, now
            if changes and head >= changes[0][0]:
                _, w, kernel = changes.pop(0)
                chaos.control(run, [(kernel, 1)] * w, kernel)
            for at, pid in [x for x in wake if x[0] <= now]:
                wake.remove((at, pid))
                chaos.send(pid, signal.SIGCONT)
            if todo and head >= todo[0][0] and now - ref >= todo[0][1] * interval:
                kind = todo[0][2]
                workers = chaos.children(p.pid)
                if kind in ("coordinator", "all"):
                    p.kill()
                    for pid in workers if kind == "all" else []:
                        chaos.send(pid, signal.SIGKILL)
                    p.wait()
                    if p.returncode != -9:  # it had already finished
                        continue
                    last = None
                    with open(log) as f:
                        for line in f:
                            part = line.split()
                            if int(part[3]) == p.pid:
                                last = part[1]
                    seen["coordinator_kills"] += 1
                    seen["in_window"] += last in chaos.WINDOW
                    seen["worker_kills"] += len(workers) if kind == "all" else 0
                elif not workers:  # no worker yet: keep the event for the next pass
                    time.sleep(0.001)
                    continue
                elif kind == "worker":
                    chaos.send(rng.choice(workers), signal.SIGKILL)
                    seen["worker_kills"] += 1
                else:
                    pid = rng.choice(workers)
                    chaos.send(pid, signal.SIGSTOP)
                    wake.append((now + rng.uniform(0.1, 3), pid))
                    seen["stops"] += 1
                seen["kill_all"] += kind == "all"
                todo.pop(0)
                ref = time.monotonic()
            time.sleep(0.001)
    finally:
        for _, pid in wake:
            chaos.send(pid, signal.SIGCONT)
        if p.poll() is None:
            p.kill()
            p.wait()
    lab.verify_golden(run)
    applied = re.findall(r'"event":"control","t":\d+,"workers":(\d+),"kernels":"(\w+)[a-z0-9,]*"', chaos.events(run))
    applied = list(dict.fromkeys((int(w), k) for w, k in applied))
    assert not changes and applied == APPLIED, "schedule %s" % applied
    shutil.rmtree(run)
    os.remove(log)
    os.remove(run + ".stderr")
    seen["undelivered"] = len(todo)
    return seen


def record(lab, seed, binary):
    started = time.monotonic()
    line = {"seed": seed, "result": "golden", "binary": binary}
    try:
        line.update(one(lab, seed))
    except Exception as e:  # the run directory is kept for diagnosis
        line.update(result="FAIL", error=str(e)[:800], work=lab.work)
    line["duration_s"] = round(time.monotonic() - started, 1)
    line["load1"] = round(os.getloadavg()[0], 1)
    return line


def load():
    done = {}
    if os.path.exists(RESULTS):
        with open(RESULTS) as f:
            for text in f:
                try:
                    line = json.loads(text)
                except ValueError:
                    continue  # torn last line
                done[line["seed"]] = line
    return done


def upper95(failures, n):
    """One-sided 95% Clopper-Pearson upper bound on p: P(X <= failures | n, p) = 0.05."""
    lo, hi = failures / n, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        cdf = sum(math.exp(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
                           + k * math.log(p) + (n - k) * math.log1p(-p)) for k in range(failures + 1))
        lo, hi = (p, hi) if cdf > 0.05 else (lo, p)
    return hi


def report():
    lines = list(load().values())
    n = len(lines)
    bad = [x for x in lines if x["result"] != "golden"]
    total = lambda key: sum(x.get(key, 0) for x in lines)
    both = sum(x.get("worker_kills", 0) > 0 and x.get("coordinator_kills", 0) > 0 for x in lines)
    print("m6: %d/%d golden, %d failed %s" % (n - len(bad), n, len(bad), [x["seed"] for x in bad][:20]))
    print("m6: 95%% upper bound on per-run failure probability %.6f (Clopper-Pearson one-sided; 3/N = %.6f)"
          % (upper95(len(bad), n), 3 / n))
    print("m6: kill -9 delivered: worker %d, coordinator %d (of which kill-all %d); stop/cont %d; undelivered events %d"
          % (total("worker_kills"), total("coordinator_kills"), total("kill_all"), total("stops"), total("undelivered")))
    print("m6: runs with both a worker and a coordinator kill: %d" % both)
    print("m6: coordinator kills inside the commit window: %d/%d = %.1f%%"
          % (total("in_window"), total("coordinator_kills"), 100 * total("in_window") / max(total("coordinator_kills"), 1)))
    print("m6: sum of run durations %.0f s (%.0f s of wall time at width %d); median run %.1f s; median load1 %.1f"
          % (total("duration_s"), total("duration_s") / WIDTH, WIDTH,
             sorted(x["duration_s"] for x in lines)[n // 2], sorted(x["load1"] for x in lines)[n // 2]))
    return not bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=1000)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        return 0 if report() else 1
    assert abs(upper95(0, 1000) - (1 - 0.05 ** 0.001)) < 1e-9
    os.makedirs(OUT, exist_ok=True)
    chaos.SLICE.clear()
    chaos.SLICE.update(json.load(open(os.path.join(chaos.ROOT, "tools/gpt.json"))))
    with open(chaos.BIN, "rb") as f:
        binary = hashlib.sha256(f.read()).hexdigest()[:16]
    done = load()
    assert all(x["binary"] == binary for x in done.values()), "results come from another binary; move %s" % RESULTS
    todo = [s for s in range(1, a.runs + 1) if s not in done]
    print("m6: %d done, %d to run, binary %s" % (len(done), len(todo), binary), flush=True)
    if todo:
        lab = chaos.Lab(os.path.join(OUT, "work"), "gpt")
        assert lab.head == GOLDEN, "golden head %s" % lab.head
        with open(RESULTS, "a+") as out, cf.ThreadPoolExecutor(WIDTH) as pool:
            out.seek(0)
            if (text := out.read()) and not text.endswith("\n"):
                out.write("\n")
            jobs = [pool.submit(record, lab, s, binary) for s in todo]
            for i, job in enumerate(cf.as_completed(jobs), 1):
                line = job.result()
                out.write(json.dumps(line) + "\n")
                out.flush()
                if line["result"] != "golden" or i % 10 == 0 or len(todo) <= 10:
                    print("m6: %d/%d this session, seed %d %s %s" % (i, len(todo), line["seed"], line["result"],
                                                                      line.get("error", "")[:300]), flush=True)
    return 0 if report() else 1


if __name__ == "__main__":
    sys.exit(main())
