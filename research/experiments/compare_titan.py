"""Crash and resume checks against torchtitan's Trainer on CPU (gloo).

torchtitan assumes CUDA. To run it on CPU this harness applies two shims in the
child process, both outside the checkpoint, data loader and resume code:
  1. device_type/device_module -> a torch.cpu stand-in,
  2. FlexAttention (no CPU backward) -> causal scaled_dot_product_attention.

Usage: python compare_titan.py <workdir> [kill_trials]
Writes <workdir>/titan.json and prints it. Child mode is internal.
"""
import argparse
import dataclasses
import hashlib
import json
import os
import random
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

N, K = 30, 10
ME = os.path.abspath(__file__)


def shim_device():
    import types

    import torch
    import torchtitan.tools.utils as U

    n = types.SimpleNamespace
    m = types.ModuleType("cpu_shim")
    m.__dict__.update({k: getattr(torch.cpu, k) for k in dir(torch.cpu) if not k.startswith("__")})
    m.current_device = lambda: 0
    m.get_device_name = lambda *a: "cpu"
    m.get_device_properties = lambda *a: n(total_memory=2**34, name="cpu")
    m.reset_peak_memory_stats = m.empty_cache = m.synchronize = lambda *a: None
    m.memory_stats = lambda *a: {}
    m.memory = n(_record_memory_history=lambda *a, **k: None)
    m.is_initialized = lambda: True
    U.device_type, U.device_module = "cpu", m


def shim_attention():
    import torch.nn.functional as F
    from torchtitan.models.common.attention import attention

    def flex(q, k, v, *, scale=None, enable_gqa=False, **kw):  # q, k, v: (1, heads, tokens, dim)
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale, enable_gqa=enable_gqa), None

    attention.FlexInnerAttention.compiled_flex_attn = staticmethod(flex)


def child(a):
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    if not a.no_shim:
        shim_device()
    import torch

    torch.set_num_threads(1)
    from tokenizers import Tokenizer, models, pre_tokenizers
    from torchtitan.components.checkpointer.dcp import CheckpointManager
    from torchtitan.components.data.dataset import SingleDatasetConfig
    from torchtitan.components.data.loader import GrainDataLoader
    from torchtitan.components.data.packing import ConcatThenSplitPackingConfig
    from torchtitan.components.data.sources import IndexedJsonlSource
    from torchtitan.components.data.text_datasets import TextProcessor
    from torchtitan.components.loss import CrossEntropyLoss
    from torchtitan.components.optim import Optim
    from torchtitan.components.optim.optimizer import AdamW, OptimizersContainer
    from torchtitan.config.configs import DebugConfig, TrainingConfig
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.models.llama3 import flavors
    from torchtitan.trainer import Trainer

    if not a.no_shim:
        shim_attention()

    assets = os.path.join(a.out, f"assets_r{rank}")
    os.makedirs(assets, exist_ok=True)
    vocab = {"<bos>": 0, "<eos>": 1, "<unk>": 2, **{f"w{i}": i for i in range(3, 2048)}}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.save(os.path.join(assets, "tokenizer.json"))
    with open(os.path.join(assets, "tokenizer_config.json"), "w") as f:
        json.dump({"bos_token": "<bos>", "eos_token": "<eos>"}, f)
    data = os.path.join(assets, "data.jsonl")
    with open(data, "w") as f:  # doc i starts with token i+3, so the first token names the sample
        for i in range(512):
            f.write(json.dumps({"text": " ".join(f"w{(i + j) % 2000 + 3}" for j in range(30))}) + "\n")

    dataset = SingleDatasetConfig(source=IndexedJsonlSource.Config(patterns=(data,)), processor=TextProcessor.Config())
    if a.pack:
        dataset = ConcatThenSplitPackingConfig(dataset=dataset)
    parallelism = ParallelismConfig(data_parallel_replicate_degree=world, data_parallel_shard_degree=1)
    model = flavors._debugmodel("flex", seq_len=32, parallelism=parallelism)
    model = dataclasses.replace(model, layers=model.layers[:2])  # 6 -> 2 layers, for CPU time
    cfg = Trainer.Config(
        model=model,
        parallelism=parallelism,
        optim=Optim.Config(optimizer=OptimizersContainer.Config(
            optimizers=[AdamW.Config(pattern=".*", lr=a.lr)]), max_norm=a.max_norm),
        loss=CrossEntropyLoss.Config(),
        debug=DebugConfig(seed=0, deterministic=True),  # default seed is random per run
        hf_assets_path=assets,
        dump_folder=os.path.join(a.out, "dump"),
        training=TrainingConfig(num_tokens_per_microbatch_per_dp_rank=a.tokens,
                                num_tokens_per_train_step=a.tokens * world * a.ga, steps=a.steps),
        dataloader=GrainDataLoader.Config(
            dataset=dataset,
            num_prefetch_microbatches=a.prefetch),
        checkpointer=CheckpointManager.Config(folder=a.ck, interval=a.interval, load_step=a.load_step,
                                              last_save_model_only=bool(a.model_only_last)),
    )
    trainer = Trainer(cfg)
    engine = trainer.engine
    log = open(os.path.join(a.out, f"log_{a.tag}_r{rank}.jsonl"), "w")
    pending, raw = [], []

    orig_gen = trainer.microbatch_generator

    def gen(loader):
        for mb in orig_gen(loader):
            t = mb.as_input_dict()["input"].flatten().tolist()
            # id 0 is both <bos> and padding: a sample starts where a 0 is followed by a token
            pending.extend(t[j + 1] - 3 for j in range(len(t) - 1) if t[j] == 0 and t[j + 1] > 1)
            if a.pack:
                raw.extend(t)
            yield mb

    trainer.microbatch_generator = gen
    orig_fb = engine.forward_backward

    def fb(*args, **kw):
        res = orig_fb(*args, **kw)
        log.write(json.dumps({"ids": pending[:], "loss": float(res.loss).hex(), **({"tokens": raw[:]} if raw else {})}) + "\n")
        log.flush()
        pending.clear()
        raw.clear()
        return res

    engine.forward_backward = fb
    ck = engine.checkpointer
    orig_save, orig_load = ck.save, ck.load

    def save(step, last_step=False):
        if not ck._should_save(step, last_step):
            return orig_save(step, last_step=last_step)
        print(f"SAVE_BEGIN {step}", flush=True)
        done = orig_save(step, last_step=last_step)
        print(f"SAVE_END {step}", flush=True)
        if step == a.die_after:
            os._exit(137)
        return done

    def load(*args, **kw):
        done = orig_load(*args, **kw)
        print(f"START_STEP {engine.num_completed_steps}", flush=True)
        return done

    ck.save, ck.load = save, load
    trainer.train()

    h = hashlib.sha256()
    for part in engine.model_parts:
        for k, v in sorted(part.state_dict().items()):
            v = v.full_tensor() if hasattr(v, "full_tensor") else v
            h.update(k.encode() + v.detach().contiguous().view(torch.uint8).numpy().tobytes())
    if rank == 0:
        print(f"FINAL {h.hexdigest()}", flush=True)
    trainer.close()


DEFAULTS = dict(tokens=64, ga=1, prefetch=2, lr=1e-3, max_norm=1.0, die_after=0, steps=N, interval=K,
                load_step=-1, model_only_last=0, pack=0)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def cmd(out, tag, ck, world=1, no_shim=False, **kw):
    c = [sys.executable]
    env = dict(os.environ, OMP_NUM_THREADS="1", HF_HUB_OFFLINE="1", WANDB_MODE="disabled")
    if world > 1:
        c += ["-m", "torch.distributed.run", "--standalone", "--nproc_per_node", str(world)]
    else:
        env.update(RANK="0", LOCAL_RANK="0", WORLD_SIZE="1", MASTER_ADDR="127.0.0.1", MASTER_PORT=str(free_port()))
    c += [ME, "--child", "--out", out, "--tag", tag, "--ck", ck]
    for k, v in {**DEFAULTS, **kw}.items():
        c += ["--" + k.replace("_", "-"), str(v)]
    return c + (["--no-shim"] if no_shim else []), env


def run(out, tag, ck, **kw):
    os.makedirs(out, exist_ok=True)
    c, env = cmd(out, tag, ck, **kw)
    r = subprocess.run(c, env=env, capture_output=True, text=True, timeout=900)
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
    errs = [x for x in r.stderr.splitlines() if "Error:" in x or "Exception:" in x]
    res["err"] = errs[0][:300] if errs else r.stderr[-300:]
    res["warns"] = sorted({x.strip()[-200:] for x in r.stderr.splitlines()
                           if "WARNING" in x and ("checkpoint" in x.lower() or "resum" in x.lower())})[:5]
    return res


def classify(res, gold):
    if res["rc"] != 0 or res["final"] is None:
        return "loud_fail"
    if res["final"] == gold["final"] and res["log"][:N - res["start"]] == gold["log"][res["start"]:]:
        return "exact"
    return "silent_divergence"


def flat(log):
    return [s for x in log for s in x["ids"]]


def listing(ck):
    if not os.path.isdir(ck):
        return {}
    return {d: {f: os.path.getsize(os.path.join(ck, d, f)) for f in sorted(os.listdir(os.path.join(ck, d)))}
            for d in sorted(os.listdir(ck)) if os.path.isdir(os.path.join(ck, d))}


B = {"max_norm": 0.01}  # run B: roll back to step 10 and continue with tighter clipping


def kill_trial(w, i, frac, target, overwrite, golds, window):
    out = os.path.join(w, f"kill{'ow' if overwrite else ''}_{i}")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    ck = os.path.join(out, "ck")
    kw = {}
    if overwrite:  # roll back over run A's checkpoints and rewrite step-20
        shutil.copytree(os.path.join(w, "goldA", "ck"), ck)
        shutil.rmtree(os.path.join(ck, f"step-{N}"))
        kw = dict(B, load_step=K)
    c, env = cmd(out, "crash", ck, **kw)
    p = subprocess.Popen(c, env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                         start_new_session=True)
    guard = threading.Timer(600, p.kill)
    guard.start()
    finished = killed = False
    for line in p.stdout:
        if line.startswith(f"SAVE_BEGIN {target}"):
            time.sleep(frac * window)
            os.killpg(p.pid, signal.SIGKILL)
            killed = True
        if line.startswith(f"SAVE_END {target}"):
            finished = True
    p.wait()
    guard.cancel()
    assert killed, f"trial {i}: never reached save {target}"
    files = listing(ck)

    def digest(root):
        out = {}
        for name in (".metadata", "__0_0.distcp"):
            path = os.path.join(root, f"step-{2 * K}", name)
            if os.path.exists(path):
                with open(path, "rb") as f:
                    out[name] = hashlib.sha256(f.read()).hexdigest()
        return out

    # killed before the rewrite touched anything: the resume is run A's state under run B's clipping
    untouched = overwrite and digest(ck) == digest(os.path.join(w, "goldA", "ck"))
    res = run(out, "resume", ck, **({"max_norm": B["max_norm"]} if overwrite else {}))
    if overwrite:
        if res["rc"] != 0:
            verdict = "loud_fail"
        elif untouched:
            verdict = "old_checkpoint_loaded"
        elif res["final"] == golds["B"]["final"]:
            verdict = "exact_new_run"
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
    c, env = cmd(out, "t", os.path.join(out, "ck"))
    p = subprocess.Popen(c, env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    begin, durs = 0, []
    for line in p.stdout:
        if line.startswith("SAVE_BEGIN"):
            begin = time.monotonic()
        if line.startswith("SAVE_END"):
            durs.append(time.monotonic() - begin)
    p.wait()
    return max(durs)


def packed_block(w):
    """Batch-size change with concat-then-split packing (several documents per step)."""
    shutil.rmtree(w, ignore_errors=True)
    os.makedirs(w)
    d = lambda name: os.path.join(w, name)
    ref = run(d("order"), "g", os.path.join(w, "order", "ck"), pack=1, steps=60, interval=1000)
    def stream(res_log):
        return [t for row in res_log for t in row["tokens"]]

    order = stream(ref["log"])
    gold = run(d("gold"), "g", os.path.join(w, "gold", "ck"), pack=1)
    consumed = len(stream(gold["log"][:K]))
    assert gold["rc"] == 0 and stream(gold["log"]) == order[: len(stream(gold["log"]))], gold["err"]
    R = {"tokens_consumed_before_resume": consumed}
    for name, tokens in (("tokens64_to_64", 64), ("tokens64_to_128", 128), ("tokens64_to_32", 32)):
        reps = []
        for rep in range(2):
            out = d(f"{name}_{rep}")
            shutil.copytree(os.path.join(w, "gold", "ck"), os.path.join(out, "ck"))
            for later in (2 * K, N):
                shutil.rmtree(os.path.join(out, "ck", f"step-{later}"))
            res = run(out, "resume", os.path.join(out, "ck"), pack=1, tokens=tokens)
            seen = stream(res["log"])
            hits = [j for j in range(len(order) - 32) if order[j : j + 32] == seen[:32]]
            at = hits[0] if len(hits) == 1 else None
            reps.append({"rc": res["rc"], "start_step": res["start"], "resumed_at_token": at,
                         "tokens_skipped": None if at is None else at - consumed,
                         "contiguous_after": at is not None and seen[: len(order) - at] == order[at : at + len(seen)],
                         "err": res["err"] if res["rc"] else ""})
        R[name] = reps
        print(name, reps, flush=True)
    with open(os.path.join(w, "packed.json"), "w") as f:
        json.dump(R, f, indent=1)


def main():
    w = os.path.abspath(sys.argv[1])
    if sys.argv[2:3] == ["packed"]:
        return packed_block(w)
    trials = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    shutil.rmtree(w, ignore_errors=True)
    os.makedirs(w)
    R = {}

    def dump():  # after every section, so an interrupted run keeps what it finished
        with open(os.path.join(w, "titan.json"), "w") as f:
            json.dump(R, f, indent=1)

    d = lambda name: os.path.join(w, name)
    ckp = lambda name: os.path.join(w, name, "ck")

    r = run(d("noshim"), "g", ckp("noshim"), no_shim=True)
    R["unmodified_on_cpu"] = {"rc": r["rc"], "err": r["err"]}

    golds = {"A": run(d("goldA"), "g", ckp("goldA"))}
    A = golds["A"]
    assert A["rc"] == 0 and A["final"], A["err"]
    again = run(d("goldA2"), "g", ckp("goldA2"))
    assert (again["final"], again["log"]) == (A["final"], A["log"]), "baseline not deterministic"
    c = Counter()
    for i in range(10):
        out = d(f"clean{i}")
        cr = run(out, "crash", os.path.join(out, "ck"), die_after=K)
        assert cr["rc"] == 137, cr["err"]
        res = run(out, "resume", os.path.join(out, "ck"))
        v = classify(res, A)
        if v == "exact" and cr["log"] + res["log"] != A["log"]:
            v = "silent_divergence"
        c[v] += 1
    R["a_clean_resume"] = dict(c)
    dump()

    shutil.copytree(os.path.join(ckp("goldA"), f"step-{K}"), os.path.join(ckp("goldB"), f"step-{K}"))
    golds["B"] = run(d("goldB"), "g", ckp("goldB"), **B)
    assert golds["B"]["rc"] == 0 and golds["B"]["final"] != A["final"], golds["B"]["err"]

    window = measure_save(w) * 1.2
    R["b_save_window_s"] = round(window, 4)
    rng = random.Random(0)
    for name, overwrite in (("b_kill_first_write", False), ("b_kill_overwrite", True)):
        plan = [(i, rng.random(), 2 * K if overwrite else rng.choice((K, 2 * K))) for i in range(trials)]
        with ThreadPoolExecutor(4) as ex:
            rows = list(ex.map(lambda t: kill_trial(w, t[0], t[1], t[2], overwrite, golds, window), plan))
        R[name] = {"counts": dict(Counter(r["verdict"] for r in rows)),
                   "killed_before_save_returned": sum(not r["save_finished"] for r in rows), "rows": rows}
        dump()
        print(name, R[name]["counts"], flush=True)

    ref = run(d("order"), "g", ckp("order"), steps=100, interval=1000)
    where = {s: j for j, s in enumerate(flat(ref["log"]))}
    assert len(where) == 100 and flat(ref["log"])[:N] == flat(A["log"])  # one sample per step
    cases = {"tokens64_to_128": (1, {"tokens": 128}), "tokens64_to_32": (1, {"tokens": 32}),
             "ga1_to_2": (1, {"ga": 2}), "prefetch2_to_8": (1, {"prefetch": 8}),
             "lr1e-3_to_5e-2": (1, {"lr": 5e-2}), "world1_to_2": (1, {"world": 2}),
             "world2_to_1": (2, {"world": 1})}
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
                shutil.rmtree(os.path.join(out, "ck", f"step-{later}"))
            consumed = {s for r in orig["ranks"] for x in r[:K] for s in x["ids"]}
            res = run(out, "resume", os.path.join(out, "ck"), **kw)
            row = {"rc": res["rc"], "start_step": res["start"], "err": res["err"] if res["rc"] else "",
                   "warns": res["warns"]}
            if res["rc"] == 0:
                seen = [s for r in res["ranks"] for s in flat(r)]
                first = min(where.get(s, 10**6) for s in seen)
                row.update(consumed_before=len(consumed), resumed_at=first, skipped=max(0, first - len(consumed)),
                           repeated=len(set(seen) & consumed), samples_after=len(seen),
                           final_equals_uninterrupted=res["final"] == orig["final"])
            reps.append(row)
        R["c_changed"][name] = reps
        dump()
        print(name, reps, flush=True)

    # default last_save_model_only=True, then extend the run from the final checkpoint
    reps = []
    for rep in range(2):
        out = d(f"extend_{rep}")
        ck = os.path.join(out, "ck")
        first = run(out, "g", ck, model_only_last=1)
        assert first["rc"] == 0, first["err"]
        res = run(out, "resume", ck, model_only_last=1, steps=40)
        reps.append({"rc": res["rc"], "start_step": res["start"], "err": res["err"] if res["rc"] else "",
                     "warns": res["warns"], "steps_logged": len(res["log"])})
    R["c_extend_from_model_only_final"] = reps
    dump()
    print("extend", reps, flush=True)

    R["d_torn"] = {}
    for step in (2 * K, K):
        src = os.path.join(ckp("goldA"), f"step-{step}")
        for f in sorted(os.listdir(src)):
            for op in ("truncate", "delete"):
                reps = []
                for rep in range(2):
                    out = d(f"d_{step}_{f}_{op}_{rep}")
                    shutil.copytree(ckp("goldA"), os.path.join(out, "ck"))
                    for later in range(step + K, N + 1, K):
                        shutil.rmtree(os.path.join(out, "ck", f"step-{later}"))
                    p = os.path.join(out, "ck", f"step-{step}", f)
                    if op == "delete":
                        os.remove(p)
                    else:
                        os.truncate(p, os.path.getsize(p) // 2)
                    res = run(out, "resume", os.path.join(out, "ck"))
                    v = classify(res, A)
                    reps.append({"verdict": v, "start": res["start"], "err": res["err"] if v == "loud_fail" else ""})
                R["d_torn"][f"step-{step}/{f}:{op}"] = reps
                dump()
                print("torn", step, f, op, [(x["verdict"], x["start"]) for x in reps], flush=True)

    dump()
    slim = json.loads(json.dumps(R))
    for k in ("b_kill_first_write", "b_kill_overwrite"):
        slim[k].pop("rows")
    print(json.dumps(slim, indent=1))


if __name__ == "__main__":
    if "--child" in sys.argv:
        p = argparse.ArgumentParser()
        p.add_argument("--child", action="store_true")
        p.add_argument("--no-shim", action="store_true")
        for n in ("out", "tag", "ck"):
            p.add_argument("--" + n)
        for n, v in DEFAULTS.items():
            p.add_argument("--" + n.replace("_", "-"), type=type(v))
        child(p.parse_args())
    else:
        main()
