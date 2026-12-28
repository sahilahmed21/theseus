"""Crash and resume checks against the Hugging Face Trainer on CPU.

Usage: python compare_hf.py <workdir> [kill_trials]
Writes <workdir>/hf.json and prints it. Child mode is internal.
"""
import argparse
import hashlib
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

N, K = 30, 10  # train N steps, checkpoint every K
ME = os.path.abspath(__file__)


def child(a):
    import torch
    from torch import nn
    from transformers import Trainer, TrainerCallback, TrainingArguments

    torch.set_num_threads(1)
    rank = int(os.environ.get("RANK", 0))
    log = open(os.path.join(a.out, f"log_{a.tag}_r{rank}.jsonl"), "w")

    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return 512

        def __getitem__(self, i):
            g = torch.Generator().manual_seed(i)
            return {"idx": torch.tensor(i), "x": torch.randn(16, generator=g), "labels": torch.tensor(i % 4)}

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            # wide enough that a save takes milliseconds, so random kills can land inside it
            self.net = nn.Sequential(nn.Linear(16, 1024), nn.ReLU(), nn.Dropout(0.3),
                                     nn.Linear(1024, 1024), nn.ReLU(), nn.Linear(1024, 4))

        def forward(self, idx, x, labels):
            loss = nn.functional.cross_entropy(self.net(x), labels)
            if self.training:
                log.write(json.dumps({"ids": idx.tolist(), "loss": loss.item().hex()}) + "\n")
                log.flush()
            return {"loss": loss}

    class T(Trainer):
        def _save_checkpoint(self, *args, **kw):
            step = self.state.global_step
            print(f"SAVE_BEGIN {step}", flush=True)
            super()._save_checkpoint(*args, **kw)
            print(f"SAVE_END {step}", flush=True)
            if step == a.die_after:
                os._exit(137)

    class Loaded(TrainerCallback):
        def on_train_begin(self, args, state, control, **kw):
            print(f"START_STEP {state.global_step}", flush=True)

    torch.manual_seed(0)
    args = TrainingArguments(output_dir=a.ck, max_steps=a.steps, per_device_train_batch_size=a.bs,
                             gradient_accumulation_steps=a.ga, save_steps=K, seed=0, use_cpu=True,
                             report_to="none", dataloader_num_workers=a.workers, learning_rate=a.lr,
                             disable_tqdm=True)
    tr = T(model=M(), args=args, train_dataset=DS(), callbacks=[Loaded()])
    resume = {"none": None, "auto": True}.get(a.resume, a.resume)
    tr.train(resume_from_checkpoint=resume)
    if rank == 0:
        h = hashlib.sha256()
        for k, v in sorted(tr.model.state_dict().items()):
            h.update(k.encode() + v.numpy().tobytes())
        print(f"FINAL {h.hexdigest()}", flush=True)


def cmd(out, tag, ck, bs=8, ga=1, workers=0, lr=1e-2, resume="none", die_after=0, world=1, steps=N):
    c = [sys.executable]
    if world > 1:
        c += ["-m", "torch.distributed.run", "--standalone", "--nproc_per_node", str(world)]
    c += [ME, "--child", "--out", out, "--tag", tag, "--ck", ck, "--bs", str(bs), "--ga", str(ga),
          "--workers", str(workers), "--lr", str(lr), "--resume", resume, "--die-after", str(die_after),
          "--steps", str(steps)]
    return c


ENV = dict(os.environ, OMP_NUM_THREADS="1", HF_HUB_OFFLINE="1")


def run(out, tag, ck, **kw):
    os.makedirs(out, exist_ok=True)
    r = subprocess.run(cmd(out, tag, ck, **kw), env=ENV, capture_output=True, text=True, timeout=600)
    ranks = []
    for i in range(kw.get("world", 1)):
        p = os.path.join(out, f"log_{tag}_r{i}.jsonl")
        ranks.append([json.loads(x) for x in open(p)] if os.path.exists(p) else [])
    res = {"rc": r.returncode, "final": None, "start": None, "ranks": ranks, "log": ranks[0]}
    for line in r.stdout.splitlines():
        if line.startswith("FINAL "):
            res["final"] = line.split()[1]
        if line.startswith("START_STEP "):
            res["start"] = int(line.split()[1])
    errs = [x for x in r.stderr.splitlines() if "Error:" in x]
    res["err"] = errs[-1][:300] if errs else r.stderr[-300:]
    res["warns"] = sorted({x.strip()[:200] for x in r.stderr.splitlines() if "warn" in x.lower()})
    return res


def classify(res, gold):
    """Compare a resumed run with the uninterrupted one (grad_accum 1: one log row per step)."""
    if res["rc"] != 0 or res["final"] is None:
        return "loud_fail"
    # a resume from the final checkpoint runs one extra forward and no optimizer step, so stop the log at N
    if res["final"] == gold["final"] and res["log"][:N - res["start"]] == gold["log"][res["start"]:]:
        return "exact"
    return "silent_divergence"


def flat(log):
    return [s for x in log for s in x["ids"]]


def listing(ck):
    if not os.path.isdir(ck):
        return {}
    return {d: {f: os.path.getsize(os.path.join(ck, d, f)) for f in sorted(os.listdir(os.path.join(ck, d)))}
            for d in sorted(os.listdir(ck))}


def kill_trial(w, i, frac, target, overwrite, golds, window):
    """SIGKILL the trainer `frac * window` seconds after the save at `target` begins."""
    out = os.path.join(w, f"kill{'ow' if overwrite else ''}_{i}")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    ck = os.path.join(out, "ck")
    kw = {}
    if overwrite:  # a second, fresh run (different lr) reuses run A's output_dir and rewrites its checkpoints
        shutil.copytree(os.path.join(w, "goldA", "ck"), ck)
        shutil.rmtree(os.path.join(ck, f"checkpoint-{N}"))
        kw = {"lr": 5e-2}
    p = subprocess.Popen(cmd(out, "crash", ck, **kw), env=ENV, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True, start_new_session=True)
    guard = threading.Timer(300, p.kill)
    guard.start()
    finished = killed = False
    for line in p.stdout:
        if line.startswith(f"SAVE_BEGIN {target}"):
            time.sleep(frac * window)
            os.killpg(p.pid, signal.SIGKILL)
            killed = True
        if line.startswith(f"SAVE_END {target}"):
            finished = True  # printed before the kill took effect
    p.wait()
    guard.cancel()
    assert killed, f"trial {i}: never reached save {target}"
    files = listing(ck)
    res = run(out, "resume", ck, resume="auto", lr=kw.get("lr", 1e-2))
    if overwrite:
        # Acceptable: resume from either complete run. Anything else is a mix.
        if res["rc"] != 0:
            verdict = "loud_fail"
        elif res["final"] == golds["B"]["final"]:
            verdict = "exact_new_run"
        elif res["start"] == 2 * K and res["final"] == golds["A"]["final"]:
            verdict = "old_checkpoint_loaded"
        else:
            verdict = "silent_divergence"
    else:
        verdict = classify(res, golds["A"])
    row = {"i": i, "target": target, "delay_frac": round(frac, 3), "save_finished": finished,
           "verdict": verdict, "start": res["start"], "files": files,
           "err": res["err"] if verdict == "loud_fail" else ""}
    if verdict != "silent_divergence":
        shutil.rmtree(out, ignore_errors=True)
    return row


def measure_save(w):
    out = os.path.join(w, "timing")
    os.makedirs(out, exist_ok=True)
    p = subprocess.Popen(cmd(out, "t", os.path.join(out, "ck")), env=ENV, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True)
    begin, durs = 0, []
    for line in p.stdout:
        if line.startswith("SAVE_BEGIN"):
            begin = time.monotonic()
        if line.startswith("SAVE_END"):
            durs.append(time.monotonic() - begin)
    p.wait()
    return max(durs)


def main():
    w = os.path.abspath(sys.argv[1])
    trials = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    shutil.rmtree(w, ignore_errors=True)
    os.makedirs(w)
    R = {}
    d = lambda name: os.path.join(w, name)
    ckp = lambda name: os.path.join(w, name, "ck")

    # (a) clean save, hard exit, resume in a new process
    golds = {"A": run(d("goldA"), "g", ckp("goldA"))}
    A = golds["A"]
    assert A["rc"] == 0, A["err"]
    again = run(d("goldA2"), "g", ckp("goldA2"))
    assert (again["final"], again["log"]) == (A["final"], A["log"]), "baseline not deterministic"
    c = Counter()
    for i in range(10):
        out = d(f"clean{i}")
        cr = run(out, "crash", os.path.join(out, "ck"), die_after=K)
        assert cr["rc"] == 137, cr["err"]
        res = run(out, "resume", os.path.join(out, "ck"), resume="auto")
        v = classify(res, A)
        if v == "exact" and cr["log"] + res["log"] != A["log"]:
            v = "silent_divergence"
        c[v] += 1
    R["a_clean_resume"] = dict(c)

    # run B for the overwrite scenario: same job, another lr
    golds["B"] = run(d("goldB"), "g", ckp("goldB"), lr=5e-2)
    assert golds["B"]["rc"] == 0 and golds["B"]["final"] != A["final"]

    # (b) kill -9 during a save
    window = measure_save(w) * 1.2
    R["b_save_window_s"] = round(window, 4)
    rng = random.Random(0)
    for name, overwrite in (("b_kill_first_write", False), ("b_kill_overwrite", True)):
        plan = [(i, rng.random(), 2 * K if overwrite else rng.choice((K, 2 * K))) for i in range(trials)]
        with ThreadPoolExecutor(6) as ex:
            rows = list(ex.map(lambda t: kill_trial(w, t[0], t[1], t[2], overwrite, golds, window), plan))
        R[name] = {"counts": dict(Counter(r["verdict"] for r in rows)),
                   "killed_before_save_returned": sum(not r["save_finished"] for r in rows), "rows": rows}

    # (c) changed config on resume from checkpoint-10
    ref = run(d("order"), "g", ckp("order"), steps=64)  # one full epoch, to place resumed samples
    where = {s: j for j, s in enumerate(flat(ref["log"]))}
    assert len(where) == 512 and flat(ref["log"])[:N * 8] == flat(A["log"])
    cases = {"bs8_to_16": (1, {"bs": 16}), "bs8_to_4": (1, {"bs": 4}), "ga1_to_2": (1, {"ga": 2}),
             "workers0_to_2": (1, {"workers": 2}), "lr1e-2_to_5e-2": (1, {"lr": 5e-2}),
             "world1_to_2": (1, {"world": 2}), "world2_to_1": (2, {"world": 1})}
    R["c_changed"] = {}
    for name, (old_world, kw) in cases.items():
        reps = []
        for rep in range(2):
            out = d(f"c_{name}_{rep}")
            os.makedirs(out)
            if old_world == 1:
                orig = A
                shutil.copytree(ckp("goldA"), os.path.join(out, "ck"))
            else:
                orig = run(out, "g", os.path.join(out, "ck"), world=old_world)
                assert orig["rc"] == 0, orig["err"]
                same = run(out, "same", os.path.join(out, "cks"), world=old_world)
                assert same["final"] == orig["final"], "world>1 baseline not deterministic"
            for later in (2 * K, N):
                shutil.rmtree(os.path.join(out, "ck", f"checkpoint-{later}"))
            consumed = {s for r in orig["ranks"] for x in r[:K] for s in x["ids"]}
            res = run(out, "resume", os.path.join(out, "ck"), resume="auto", **kw)
            row = {"rc": res["rc"], "start_step": res["start"], "err": res["err"] if res["rc"] else "",
                   "warns": res["warns"]}
            if res["rc"] == 0:
                seen = [s for r in res["ranks"] for s in flat(r)]
                first = min(where[s] for s in seen)
                row.update(consumed_before=len(consumed), resumed_at=first, skipped=max(0, first - len(consumed)),
                           repeated=len(set(seen) & consumed), samples_after=len(seen),
                           final_equals_uninterrupted=res["final"] == orig["final"])
            reps.append(row)
        R["c_changed"][name] = reps

    # (d) truncate or delete each file of a checkpoint (newest = 20, or 10 when it is the only one)
    R["d_torn"] = {}
    for step in (2 * K, K):
        src = os.path.join(ckp("goldA"), f"checkpoint-{step}")
        for f in sorted(os.listdir(src)):
            for op in ("truncate", "delete"):
                reps = []
                for rep in range(2):
                    out = d(f"d_{step}_{f}_{op}_{rep}")
                    shutil.copytree(ckp("goldA"), os.path.join(out, "ck"))
                    for later in range(step + K, N + 1, K):
                        shutil.rmtree(os.path.join(out, "ck", f"checkpoint-{later}"))
                    p = os.path.join(out, "ck", f"checkpoint-{step}", f)
                    if op == "delete":
                        os.remove(p)
                    else:
                        os.truncate(p, os.path.getsize(p) // 2)
                    res = run(out, "resume", os.path.join(out, "ck"), resume="auto")
                    v = classify(res, A)
                    reps.append({"verdict": v, "start": res["start"], "err": res["err"] if v == "loud_fail" else "",
                                 "warns": res["warns"] if v != "loud_fail" else []})
                R["d_torn"][f"checkpoint-{step}/{f}:{op}"] = reps

    json.dump(R, open(os.path.join(w, "hf.json"), "w"), indent=1)
    slim = json.loads(json.dumps(R))
    for k in ("b_kill_first_write", "b_kill_overwrite"):
        slim[k].pop("rows")
    print(json.dumps(slim, indent=1))


if __name__ == "__main__":
    if "--child" in sys.argv:
        p = argparse.ArgumentParser()
        p.add_argument("--child", action="store_true")
        for n in ("out", "tag", "ck", "resume"):
            p.add_argument("--" + n)
        for n in ("bs", "ga", "workers", "die-after", "steps"):
            p.add_argument("--" + n, type=int)
        p.add_argument("--lr", type=float)
        child(p.parse_args())
    else:
        main()
