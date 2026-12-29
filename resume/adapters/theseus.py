"""Theseus: the victim is SIGKILLed by a failpoint right after step K is committed, then run again.

The ids of a step are derived with tools/plan.py and checked against the sample hashes in the
commit record, so a wrong derivation stops the trial. --world is Theseus's --workers.
"""
import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from plan import shard_ids  # noqa: E402

BIN = os.path.join(ROOT, "target/release/theseus")
N, K, SHARDS, SEED = 192, 6, 4, 42
STEPS = N // 8  # one epoch at the batch size every run starts with


def theseus(*argv, env=None):
    return subprocess.run([BIN, *argv], capture_output=True, text=True, env=env)


def main():
    p = argparse.ArgumentParser()
    for name in ("--ckpt", "--ids", "--phase", "--mode"):
        p.add_argument(name, required=True)
    for name in ("--bs", "--accum", "--workers", "--shuffle", "--world"):
        p.add_argument(name, type=int, required=True)
    a = p.parse_args()
    run, data, config = (os.path.join(a.ckpt, x) for x in ("run", "data.bin", "%s.json" % a.phase))
    with open(os.path.join(ROOT, "tools/slice.json")) as f:
        cfg = json.load(f)
    cfg.update(steps=STEPS, batch=a.bs, shards=SHARDS, seed=SEED)
    with open(config, "w") as f:
        json.dump(cfg, f)
    command = ["run", run, "--config", config, "--data", data,
               *(["--inprocess"] if a.world == 1 else ["--workers", str(a.world)])]
    if a.phase != "resume":
        for step in (["gen-data", data, "--records", str(N), "--seed", "7"],
                     ["init", run, "--config", config, "--data", data]):
            r = theseus(*step)
            if r.returncode:
                sys.exit(r.stderr)

    if a.phase == "victim":
        # count the failpoint hits on a scratch copy to find the one right after commit K
        probe, hits = os.path.join(a.ckpt, "probe"), os.path.join(a.ckpt, "hits")
        theseus("init", probe, "--config", config, "--data", data)
        r = theseus(*[probe if x == run else x for x in command],
                    env=dict(os.environ, THESEUS_FP_COUNT="1", THESEUS_FP_LOG=hits))
        with open(hits) as f:
            index = next(x.split()[0] for x in f if x.split()[1:3] == ["step.dispatched", str(K)])
        r = theseus(*command, env=dict(os.environ, THESEUS_FP="coordinator:" + index))
        assert r.returncode == -9, (r.returncode, r.stderr[-500:])
    else:
        r = theseus(*command)
        if r.returncode:
            sys.stderr.write(r.stderr)
            sys.exit(r.returncode)

    commits = os.path.join(run, "commits")
    head = max(int(x.split(".")[0]) for x in os.listdir(commits) if x.endswith(".json"))
    if a.phase == "victim":
        assert head == K, "killed at head %d, want %d" % (head, K)
    first = K + 1 if a.phase == "resume" else 1
    for step in range(first, head + 1):
        with open(os.path.join(commits, "%010d.json" % step)) as f:
            record = json.load(f)["step"]
        ids = []
        for shard in record["shards"]:
            got = shard_ids(SEED, N, a.bs, SHARDS, step - 1, shard["s"])
            assert shard["samples"] == hashlib.sha256(struct.pack("<%dQ" % len(got), *got)).hexdigest(), step
            ids += got
        with open("%s.r0.jsonl" % a.ids, "a") as f:
            f.write(json.dumps({"step": step, "rank": 0, "ids": ids}) + "\n")

    if a.phase == "victim":
        print("CKPT %d" % K, flush=True)
        time.sleep(600)
    with open(os.path.join(commits, "%010d.json" % head), "rb") as f:
        print("STATE %s" % hashlib.sha256(f.read()).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
