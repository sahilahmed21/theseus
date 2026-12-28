"""Crash and recovery checks against TorchFT on CPU (gloo).

TorchFT keeps no checkpoint on disk. A restarted replica receives model and
optimizer state from a peer over HTTP, so "crash during save" here means
kill -9 during that transfer.

Every replica group has one rank and computes the same batch at each step. With
at most two replicas the mean gradient (g+g)/2 equals g bit for bit (three would
not: (g+g+g)/3 rounds). A committed
weight hash at step t must therefore equal the uninterrupted run's hash at t,
whatever the membership was.

Usage: python compare_torchft.py <workdir> [kill_trials] [block,block,...]
Blocks are 1/sender, 0/truncated_once and so on (async_quorum/name); default is all.
Writes <workdir>/torchft.json and prints it. Child mode is internal.
"""
import argparse
import hashlib
import json
import os
import queue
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
from datetime import timedelta

ME = os.path.abspath(__file__)
LIGHTHOUSE = os.path.join(os.path.dirname(sys.executable), "torchft_lighthouse")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def child(a):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    from torchft import DistributedDataParallel, Manager, Optimizer, ProcessGroupGloo
    from torchft.checkpointing import http_transport

    if a.truncate_send:  # sender writes only half of the full state, as a dying sender would
        orig_save = http_transport._streaming_save

        sent = []

        def half(obj, f):
            import io

            buf = io.BytesIO()
            orig_save(obj, buf)
            data = buf.getvalue()
            big = len(data) > 1 << 20  # the full state, not the metadata
            cut = big and (a.truncate_send == 2 or not sent)
            sent.extend([1] if big else [])
            f.write(data[: len(data) // 2] if cut else data)

        http_transport._streaming_save = half

    class Traced(http_transport.HTTPTransport):
        def send_checkpoint(self, *args, **kw):
            print("SERVING", flush=True)
            return super().send_checkpoint(*args, **kw)

        def recv_checkpoint(self, *args, **kw):
            print("RECV_BEGIN", flush=True)
            try:
                out = super().recv_checkpoint(*args, **kw)
            except BaseException as e:
                print(f"RECV_FAIL {type(e).__name__}", flush=True)
                raise
            print("RECV_END", flush=True)
            return out

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(64, 2048), nn.ReLU(), nn.Linear(2048, 2048), nn.ReLU(), nn.Linear(2048, 8))
    sgd = torch.optim.SGD(model.parameters(), lr=1e-2, momentum=0.9)
    store = torch.distributed.TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False)  # torchrun's job
    manager = Manager(
        pg=ProcessGroupGloo(timeout=timedelta(seconds=10)),
        min_replica_size=1,
        load_state_dict=lambda sd: (model.load_state_dict(sd["model"]), sgd.load_state_dict(sd["optim"])),
        state_dict=lambda: {"model": model.state_dict(), "optim": sgd.state_dict()},
        use_async_quorum=bool(a.async_quorum),
        init_sync=bool(a.init_sync),
        timeout=timedelta(seconds=10),
        quorum_timeout=timedelta(seconds=30),
        connect_timeout=timedelta(seconds=10),
        rank=0,
        world_size=1,
        store_addr="127.0.0.1",
        store_port=store.port,
        lighthouse_addr=a.lighthouse,
        replica_id=a.name,
        checkpoint_transport=Traced(timeout=timedelta(seconds=10), num_chunks=0),
    )
    ddp = DistributedDataParallel(manager, model)
    opt = Optimizer(manager, sgd)

    def digest():
        h = hashlib.sha256()
        for p in model.parameters():
            h.update(p.detach().numpy().tobytes())
        return h.hexdigest()[:16]

    while manager.current_step() < a.steps:
        opt.zero_grad()  # starts the quorum
        manager.wait_quorum()
        step = manager.current_step()
        g = torch.Generator().manual_seed(step)
        x, y = torch.randn(32, 64, generator=g), torch.randint(0, 8, (32,), generator=g)
        loss = nn.functional.cross_entropy(ddp(x), y)
        loss.backward()
        opt.step()  # should_commit, then the real step only if it returns True
        if manager.current_step() > step:
            print(f"COMMIT {manager.current_step()} {digest()} {manager.num_participants()}", flush=True)
        time.sleep(a.pause)
    print("DONE", flush=True)
    os._exit(0)


class Cluster:
    def __init__(self, out, async_quorum, pause=0.05, steps=10**6, init_sync=True, min_replicas=1):
        self.init_sync = init_sync
        os.makedirs(out, exist_ok=True)
        self.out, self.async_quorum, self.pause, self.steps = out, async_quorum, pause, steps
        self.events = queue.Queue()
        self.procs, self.all, self.commits, self.errors = {}, [], [], []
        port = free_port()
        self.addr = f"http://127.0.0.1:{port}"
        self.lh = subprocess.Popen(
            [LIGHTHOUSE, "--min_replicas", str(min_replicas), "--bind", f"127.0.0.1:{port}", "--heartbeat_timeout_ms", "1000"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def start(self, name, truncate_send=0):
        env = dict(os.environ, OMP_NUM_THREADS="1")
        err = open(os.path.join(self.out, f"{name}_{len(self.all)}.err"), "w")
        p = subprocess.Popen(
            [sys.executable, ME, "--child", "--name", name, "--lighthouse", self.addr,
             "--async-quorum", str(int(self.async_quorum)), "--init-sync", str(int(self.init_sync)),
             "--pause", str(self.pause), "--steps", str(self.steps),
             "--truncate-send", str(int(truncate_send))],
            env=env, stdout=subprocess.PIPE, stderr=err, text=True)
        p.name, p.inc, p.step, p.done = name, len(self.all), 0, False
        self.procs[name] = p
        self.all.append(p)

        def pump():
            for line in p.stdout:
                self.events.put((p, line.split()))
            self.events.put((p, ["EXIT", str(p.wait())]))

        threading.Thread(target=pump, daemon=True).start()
        return p

    def wait(self, pred, timeout=90):
        """Consume events until pred(proc, words) is true. False on timeout."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            try:
                p, w = self.events.get(timeout=0.2)
            except queue.Empty:
                continue
            if w[0] == "COMMIT":
                p.step = int(w[1])
                self.commits.append((p.name, p.inc, int(w[1]), w[2], int(w[3])))
            if w[0] == "DONE":
                p.done = True
            if w[0] == "RECV_FAIL":
                self.errors.append((p.name, p.inc, w[1]))
            if pred(p, w):
                return True
        return False

    def kill(self, name):
        p = self.procs[name]
        p.send_signal(signal.SIGKILL)
        p.wait()
        p.killed = True

    def reach(self, names, step, timeout=90):
        return self.wait(lambda p, w: all(self.procs[n].step >= step for n in names), timeout)

    def close(self):
        for p in self.all:
            if p.poll() is None:
                p.killed = True  # our own teardown, not a crash
                p.kill()
                p.wait()
        self.lh.kill()
        self.lh.wait()

    def verdict(self, golden, progressed):
        bad = [c for c in self.commits if c[2] in golden and golden[c[2]] != c[3]]
        crashed = [(p.name, p.inc, p.poll()) for p in self.all
                   if p.poll() not in (None, 0) and not getattr(p, "killed", False)]
        if bad:
            return "silent_divergence", {"first": bad[0], "count": len(bad),
                                         "replicas": sorted({f"{c[0]}#{c[1]}" for c in bad})}
        if not progressed or crashed:
            return "loud_or_stalled", {"crashed": crashed}
        return "exact", {}


def golden_run(w):
    c = Cluster(os.path.join(w, "golden"), True, pause=0.0, steps=1000)
    c.start("g0")
    ok = c.wait(lambda p, words: words[0] == "DONE", 300)
    c.close()
    assert ok, "golden run did not finish"
    return {c_[2]: c_[3] for c_ in c.commits}


def heal_trial(w, golden, i, async_quorum, victim, frac, window):
    """Two replicas. r1 is killed and restarted so it must fetch state, then `victim` is killed
    `frac * window` seconds after the transfer starts and restarted.
    victim: none (plain restart) | receiver (r1) | sender (r0, the only peer: its state is lost)."""
    out = os.path.join(w, f"t_{int(async_quorum)}_{victim}_{i}")
    shutil.rmtree(out, ignore_errors=True)
    c = Cluster(out, async_quorum)
    row = {"i": i, "victim": victim, "frac": round(frac, 3)}
    try:
        for n in ("r0", "r1"):
            c.start(n)
        ok = c.reach(("r0", "r1"), 5)
        c.kill("r1")
        c.start("r1")

        def began(p, words):
            return p is c.procs["r1"] and words[0] == "RECV_BEGIN"

        ok = ok and c.wait(began)
        if ok and victim != "none":
            finished = c.wait(lambda p, words: p is c.procs["r1"] and words[0] in ("RECV_END", "RECV_FAIL"),
                              frac * window)
            row["transfer_finished_before_kill"] = finished
            target = "r1" if victim == "receiver" else "r0"
            c.kill(target)
            c.start(target)
        if ok:
            goal = max(p.step for p in c.all) + 15
            ok = c.reach(("r0", "r1"), goal)
    finally:
        c.close()
    row["verdict"], row["detail"] = c.verdict(golden, ok)
    row["commits_checked"] = sum(x[2] in golden for x in c.commits)
    row["commits_past_golden"] = sum(x[2] not in golden for x in c.commits)
    row["recv_errors"] = c.errors
    if row["verdict"] == "exact":
        shutil.rmtree(out, ignore_errors=True)
    else:  # keep (replica, incarnation, step, weight hash, participants) for diagnosis
        with open(os.path.join(out, "commits.json"), "w") as f:
            json.dump({"golden": golden, "commits": c.commits}, f)
    return row


def startup_trial(w, golden, i, async_quorum, init_sync):
    """No kill at all: two replicas start together and train. The lighthouse waits for both
    (min_replicas=2), so both are in the first quorum."""
    out = os.path.join(w, f"start_{int(async_quorum)}{int(init_sync)}_{i}")
    shutil.rmtree(out, ignore_errors=True)
    c = Cluster(out, async_quorum, init_sync=init_sync, min_replicas=2)
    try:
        c.start("r0")
        c.start("r1")
        ok = c.reach(("r0", "r1"), 10)
    finally:
        c.close()
    verdict, detail = c.verdict(golden, ok)
    first = [x for x in c.commits if x[2] == 1]
    shutil.rmtree(out, ignore_errors=True)
    return {"verdict": verdict, "participants_at_step_1": sorted({x[4] for x in first}),
            "step_1_hashes": sorted({x[3] for x in first})}


def startup_block(w, golden, trials):
    R = {}
    for async_quorum in (True, False):
        for init_sync in (True, False):
            with ThreadPoolExecutor(3) as ex:
                rows = list(ex.map(lambda i: startup_trial(w, golden, i, async_quorum, init_sync), range(trials)))
            key = f"async_quorum={async_quorum},init_sync={init_sync}"
            R[key] = {"counts": dict(Counter(r["verdict"] for r in rows)),
                      "with_2_participants_at_step_1": sum(2 in r["participants_at_step_1"] for r in rows),
                      "step_1_hashes": dict(Counter(h for r in rows for h in r["step_1_hashes"]))}
            print(key, R[key], "golden step 1:", golden[1], flush=True)
    with open(os.path.join(w, "startup.json"), "w") as f:
        json.dump(R, f, indent=1)


def torn_trial(w, golden, i, async_quorum, mode):
    """The only peer serves a half-written state to a joining replica (mode 1: once, 2: every time)."""
    out = os.path.join(w, f"torn{mode}_{int(async_quorum)}_{i}")
    shutil.rmtree(out, ignore_errors=True)
    c = Cluster(out, async_quorum)
    try:
        c.start("r0", truncate_send=mode)
        ok = c.reach(("r0",), 5)
        c.start("r1")
        ok = ok and c.wait(lambda p, words: p.name == "r1" and words[0] == "RECV_FAIL")
        at = c.procs["r0"].step
        survivor_ok = ok and c.reach(("r0",), at + 15, 60)
        joined = c.wait(lambda p, words: p.name == "r1" and words[0] == "COMMIT", 10)
    finally:
        c.close()
    bad = [x for x in c.commits if x[2] in golden and golden[x[2]] != x[3]]
    return {"recv_failed_loudly": bool(c.errors), "errors": sorted({e[2] for e in c.errors}),
            "failed_fetches": len(c.errors), "survivor_progressed": survivor_ok,
            "joiner_committed": joined, "wrong_hash_commits": len(bad),
            "wrong_by": sorted({x[0] for x in bad}), "joiner_exit": None if getattr(c.procs["r1"], "killed", False) else c.procs["r1"].poll(),
            "survivor_steps_after_first_failure": c.procs["r0"].step - at if ok else None}


def main():
    w = os.path.abspath(sys.argv[1])
    trials = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    only = sys.argv[3].split(",") if len(sys.argv) > 3 else None
    shutil.rmtree(w, ignore_errors=True)
    os.makedirs(w)
    golden = golden_run(w)
    assert golden == golden_run(os.path.join(w, "again")), "golden run not deterministic"
    R = {}
    if only is None or "startup" in only:
        startup_block(w, golden, 30)
    if only == ["startup"]:
        return
    # transfer window: time from RECV_BEGIN to RECV_END, measured on a few plain restarts
    c = Cluster(os.path.join(w, "timing"), True)
    c.start("r0")
    assert c.reach(("r0",), 3)
    c.start("r1")
    assert c.wait(lambda p, words: words[0] == "RECV_BEGIN")
    begin = time.monotonic()
    assert c.wait(lambda p, words: words[0] == "RECV_END")
    window = 1.2 * (time.monotonic() - begin)
    c.close()
    R["transfer_window_s"] = round(window, 4)

    for async_quorum in (True, False):
        key = f"async_quorum={async_quorum}"
        R[key] = {}
        rng = random.Random(0)
        for victim, n in (("none", 20), ("receiver", trials), ("sender", trials)):
            if only and f"{int(async_quorum)}/{victim}" not in only:
                continue
            plan = [(i, rng.random()) for i in range(n)]
            with ThreadPoolExecutor(3) as ex:
                rows = list(ex.map(lambda t: heal_trial(w, golden, t[0], async_quorum, victim, t[1], window), plan))
            R[key][victim] = {
                "counts": dict(Counter(r["verdict"] for r in rows)),
                "killed_mid_transfer": sum(r.get("transfer_finished_before_kill") is False for r in rows),
                "rows": rows}
            with open(os.path.join(w, "torchft.json"), "w") as f:
                json.dump(R, f, indent=1)
            print(key, victim, R[key][victim]["counts"], R[key][victim]["killed_mid_transfer"], flush=True)
        for mode, name in ((1, "truncated_once"), (2, "truncated_always")):
            if only and f"{int(async_quorum)}/{name}" not in only:
                continue
            R[key][name] = [torn_trial(w, golden, i, async_quorum, mode) for i in range(5)]
            print(key, name, R[key][name], flush=True)
            with open(os.path.join(w, "torchft.json"), "w") as f:
                json.dump(R, f, indent=1)
    json.dump(R, open(os.path.join(w, "torchft.json"), "w"), indent=1)


if __name__ == "__main__":
    if "--child" in sys.argv:
        p = argparse.ArgumentParser()
        p.add_argument("--child", action="store_true")
        p.add_argument("--name")
        p.add_argument("--lighthouse")
        for n in ("async-quorum", "init-sync", "steps", "truncate-send"):
            p.add_argument("--" + n, type=int)
        p.add_argument("--pause", type=float)
        child(p.parse_args())
    else:
        main()
