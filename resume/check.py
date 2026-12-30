#!/usr/bin/env python3
"""Stop a training run, resume it with one setting changed, and count the samples lost or repeated.

    python3 resume/check.py                      every tool, every column
    python3 resume/check.py accelerate           every tool whose name starts with "accelerate"
    python3 resume/check.py torchdata --columns "control,batch x2"
"""
import argparse
import concurrent.futures as cf
import datetime
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading

from judge import verdict

ROOT = os.path.dirname(os.path.abspath(__file__))
N, K = 192, 6  # as adapters/common.py
BASE = {"bs": 8, "accum": 1, "workers": 0, "world": 1}
# column -> (settings before the kill, settings after the resume), each as changes to BASE
COLUMNS = {
    "control": ({}, {}),
    # unchanged resumes at the settings the two "from 2" columns start at
    "control 2 workers": ({"workers": 2}, {"workers": 2}),
    "control 2 processes": ({"world": 2}, {"world": 2}),
    "batch x2": ({}, {"bs": 16}),
    "batch /2": ({}, {"bs": 4}),
    "accumulation 1 to 2": ({}, {"accum": 2}),
    "workers 0 to 2": ({}, {"workers": 2}),
    "workers 2 to 0": ({"workers": 2}, {}),
    "processes 2 to 1": ({"world": 2}, {}),
    "processes 1 to 2": ({}, {"world": 2}),
}
# row -> (adapter script, environment, adapter mode)
TOOLS = {
    "correct": ("control.py", "torchdata", "correct"),
    "broken": ("control.py", "torchdata", "broken"),
    "torchdata": ("torchdata_loop.py", "torchdata", "default"),
    "accelerate-skip_first_batches": ("accelerate_loop.py", "accelerate", "skip_first_batches"),
    "accelerate-stateful": ("accelerate_loop.py", "accelerate", "stateful"),
    "accelerate-skip_first_batches+seedable": ("accelerate_loop.py", "accelerate", "skip_first_batches+seedable"),
    "accelerate-stateful+seedable": ("accelerate_loop.py", "accelerate", "stateful+seedable"),
    "lightning-default": ("lightning_fit.py", "lightning", "default"),
    "lightning-stateful": ("lightning_fit.py", "lightning", "stateful"),
    "hf_trainer": ("hf_trainer.py", "hf", "default"),
    "torchtitan-unpacked": ("titan.py", "titan", "default"),
    "torchtitan-packed": ("titan.py", "titan", "packed"),
    "theseus": ("theseus.py", "theseus", "default"),
}
# (tool prefix, column) -> why the column cannot be measured there
NOT_APPLICABLE = {
    ("torchtitan", "workers 0 to 2"): "the loader has no worker-count setting",
    ("torchtitan", "control 2 workers"): "the loader has no worker-count setting",
    ("torchtitan", "control 2 processes"): "a finite epoch needs repeat=False, which torchtitan limits to one process",
    ("torchtitan", "workers 2 to 0"): "the loader has no worker-count setting",
    ("torchtitan", "processes 2 to 1"): "a finite epoch needs repeat=False, which torchtitan limits to one process",
    ("torchtitan", "processes 1 to 2"): "a finite epoch needs repeat=False, which torchtitan limits to one process",
    ("theseus", "accumulation 1 to 2"): "no accumulation setting; the number of logical shards is fixed per run",
    ("theseus", "workers 0 to 2"): "no data loader processes",
    ("theseus", "control 2 workers"): "no data loader processes",
    ("theseus", "workers 2 to 0"): "no data loader processes",
}
# the ids are tokens and the loader drops some even uninterrupted: the reference run says which count
FROM_REFERENCE = ("torchtitan",)
PACKAGES = ("torch", "accelerate", "lightning", "torchdata", "transformers", "datasets", "torchtitan")
ENV = dict(os.environ, OMP_NUM_THREADS="1", HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
           TOKENIZERS_PARALLELISM="false")
TIMEOUT = 600


class HarnessError(Exception):
    """The trial itself failed, so it says nothing about the tool."""


def python(env):
    if env == "theseus":  # a Rust binary; its adapter needs no packages
        return sys.executable
    return os.path.join(ROOT, ".venvs", env, "bin", "python")


def command(tool, settings, phase, ck, log, shuffle):
    script, env, mode = TOOLS[tool]
    launch = [python(env)]
    extra = []
    if env == "theseus":  # its worker processes stand in for the training processes
        extra = ["--world", str(settings["world"])]
    elif settings["world"] > 1:
        launch += ["-m", "torch.distributed.run", "--standalone", "--nproc_per_node", str(settings["world"])]
    return launch + [os.path.join(ROOT, "adapters", script), "--ckpt", ck, "--ids", log, "--phase", phase,
                     "--mode", mode, "--shuffle", str(shuffle)] + [
        x for name in ("bs", "accum", "workers") for x in ("--" + name, str(settings[name]))] + extra


def rows(prefix):
    out = []
    directory, base = os.path.split(prefix)
    for name in sorted(os.listdir(directory)):
        if name.startswith(base + ".r") and name.endswith(".jsonl"):
            with open(os.path.join(directory, name)) as f:
                out += [json.loads(line) for line in f if line.endswith("\n")]
    return out


def finish(argv, work):
    """Run to the end in its own process group: (return code, stdout, stderr)."""
    p = subprocess.Popen(argv, cwd=work, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         start_new_session=True)
    try:
        out, err = p.communicate(timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.communicate()
        raise HarnessError("timed out: %s" % " ".join(argv))
    return p.returncode, out, err


def kill_after_checkpoint(argv, work):
    """SIGKILL the whole process group once the adapter reports the checkpoint of step K."""
    errpath = os.path.join(work, "victim.stderr")
    with open(errpath, "w") as errors:
        p = subprocess.Popen(argv, cwd=work, env=ENV, stdout=subprocess.PIPE, stderr=errors, text=True,
                             start_new_session=True)
        guard = threading.Timer(TIMEOUT, os.killpg, (p.pid, signal.SIGKILL))
        guard.start()
        try:
            for line in p.stdout:
                if line.startswith("CKPT "):
                    return
            with open(errpath) as f:
                raise HarnessError("victim ended before its checkpoint: %s" % scrub(f.read())[-2000:])
        finally:
            guard.cancel()
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()


def scrub(text):
    """Results are published: paths are kept relative to the repo; $HOME and the host name are masked."""
    text = text.replace(os.path.dirname(ROOT) + os.sep, "").replace(os.path.expanduser("~"), "~")
    return text.replace(socket.gethostname(), "HOST")


def marked(text, word):
    for line in text.splitlines():
        if line.startswith(word + " "):
            return line[len(word) + 1:].strip()


def trial(tool, column, shuffle):
    for (prefix, name), reason in NOT_APPLICABLE.items():
        if tool.startswith(prefix) and column == name:
            return {"verdict": "not applicable", "reason": reason}
    if tool == "theseus" and not shuffle:
        return {"verdict": "not applicable", "reason": "always trains in a seeded permutation"}
    before, after = (dict(BASE, **x) for x in COLUMNS[column])
    os.makedirs(os.path.join(ROOT, ".work"), exist_ok=True)
    work = tempfile.mkdtemp(prefix="%s-" % tool, dir=os.path.join(ROOT, ".work"))
    ck, reference = os.path.join(work, "ck"), None
    os.makedirs(ck)
    expected, control = N, column.startswith("control")
    if control or tool.startswith(FROM_REFERENCE):
        # uninterrupted, with the settings the run is resumed with
        refck, reflog = os.path.join(work, "refck"), os.path.join(work, "ref")
        os.makedirs(refck)
        rc, out, err = finish(command(tool, after, "ref", refck, reflog, shuffle), work)
        ids = [i for row in rows(reflog) for i in row["ids"]]
        state = marked(out, "STATE")
        complete = len(ids) == len(set(ids)) and (tool.startswith(FROM_REFERENCE) or len(ids) == N)
        if rc or state is None or not ids or not complete:
            raise HarnessError("reference run: rc=%d, %d ids, %s" % (rc, len(ids), scrub(err)[-2000:]))
        if tool.startswith(FROM_REFERENCE):
            expected = set(ids)
        if control:
            reference = state
    vlog, rlog = os.path.join(work, "victim"), os.path.join(work, "resumed")
    kill_after_checkpoint(command(tool, before, "victim", ck, vlog, shuffle), work)
    rc, out, err = finish(command(tool, after, "resume", ck, rlog, shuffle), work)
    noise = "\n".join(x for x in out.splitlines() if not x.startswith(("CKPT ", "STATE ")))
    result = verdict(expected, K, rows(vlog), rows(rlog), rc, scrub(noise + "\n" + err), reference,
                     marked(out, "STATE"))
    if rc:
        result["error"] = scrub(err.strip())[-1500:]
    return result


def cell(tool, column, shuffle):
    """Two runs that must agree."""
    first, second = trial(tool, column, shuffle), trial(tool, column, shuffle)
    same = ("verdict", "lost", "repeated")
    if [first.get(x) for x in same] != [second.get(x) for x in same]:
        raise HarnessError("runs disagree: %s vs %s" % ([first.get(x) for x in same], [second.get(x) for x in same]))
    return first


def versions(env):
    if env == "theseus":
        repo = os.path.dirname(ROOT)
        return {"theseus": subprocess.run(["git", "-C", repo, "log", "-1", "--format=%h", "--", "crates"],
                                          capture_output=True, text=True, check=True).stdout.strip()}
    code = ("import importlib.metadata as m, json\nout = {}\n"
            "for p in %r:\n    try: out[p] = m.version(p)\n    except m.PackageNotFoundError: pass\n"
            "print(json.dumps(out))" % (PACKAGES,))
    return json.loads(subprocess.run([python(env), "-I", "-c", code], capture_output=True, text=True, check=True).stdout)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tools", nargs="*", help="row names or prefixes; default all")
    ap.add_argument("--columns", default=",".join(COLUMNS))
    ap.add_argument("--out", help="default resume/results, or resume/results/dev with --dev")
    ap.add_argument("--dev", action="store_true", help="the accelerate and lightning rows on pinned development commits")
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    columns = [c.strip() for c in a.columns.split(",")]
    wanted = [t for t in TOOLS if not a.tools or any(t == x or t.startswith(x + "-") for x in a.tools)]
    unknown = [x for x in a.tools if not any(t == x or t.startswith(x + "-") for t in TOOLS)]
    if unknown or set(columns) - set(COLUMNS):
        ap.error("unknown tool or column: %s" % (unknown or sorted(set(columns) - set(COLUMNS))))
    if a.dev:  # same adapters, in the environments with the development builds
        wanted = [t for t in wanted if TOOLS[t][1] in ("accelerate", "lightning")]
        for t in wanted:
            TOOLS[t] = (TOOLS[t][0], TOOLS[t][1] + "-dev", TOOLS[t][2])
    a.out = a.out or os.path.join(ROOT, "results", *(["dev"] if a.dev else []))
    os.makedirs(a.out, exist_ok=True)
    failed = 0
    for tool in wanted:
        env = TOOLS[tool][1]
        if not os.path.exists(python(env)):
            print("%s: not installed. Run: resume/setup.sh %s" % (tool, env))
            failed += 1
            continue
        path = os.path.join(a.out, tool + ".json")
        result = {"cells": {}}
        if os.path.exists(path):
            with open(path) as f:
                result = json.load(f)
        result.update(tool=tool, date=datetime.date.today().isoformat(), versions=versions(env))
        with cf.ThreadPoolExecutor(a.jobs) as pool:
            jobs = {pool.submit(cell, tool, c, s): (c, s) for c in columns for s in (0, 1)}
            for job in cf.as_completed(jobs):
                column, shuffle = jobs[job]
                try:
                    got = job.result()
                except HarnessError as e:
                    got, failed = {"verdict": "harness error", "reason": scrub(str(e))[-1500:]}, failed + 1
                result["cells"].setdefault(column, {})["shuffle=%d" % shuffle] = got
                print("%-28s %-20s shuffle=%d  %s%s" % (tool, column, shuffle, got["verdict"],
                                                        "  (warned)" if got.get("warned") else ""), flush=True)
                if got["verdict"] == "harness error":
                    print("    " + got["reason"].replace("\n", "\n    ")[-800:])
        with open(path, "w") as f:
            json.dump(result, f, indent=1, sort_keys=True)
            f.write("\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
