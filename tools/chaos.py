#!/usr/bin/env python3
"""Fault and conformance harness (TESTING 3, 4 and 6). M3 extends it.

    chaos.py [--work DIR] golden|matrix|corrupt|g9|strace|writes|oracle|selftest|failpoints|nc|quick|all
    chaos.py [--work DIR] g1|dup|demo|targeted|campaign|ncm3|nc23|cost [--runs N] [--seed S]
    chaos.py [--work DIR] --model gpt golden|smoke|g1|failpoints|campaign [--runs N] [--seed S]

quick also runs writes, demo, enospc and fulllog.

`ci` is selftest, demo and nc9. `quick` is everything in the first line except `failpoints` and `nc`. The second
line runs real worker processes (TESTING 3, 4.2, 4.3, 6). The binary under test is
target/release/theseus; build it first.

`--model gpt` (PLAN M5) runs tools/gpt.json on the frozen byte corpus
tools/gpt_corpus.bin; its `g1` is the reduced grid W in {1, 3, 8} x both kernels, and
its `failpoints` runs 10 steps (all in warmup, so lr(t) is as in the full run) and
kills in steps 0, 1 and 9, at the first, middle and last hit of each name per step.
"""
import argparse
import collections
import concurrent.futures as cf
import hashlib
import json
import os
import random
import re
import resource
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "target/release/theseus")
CHECK = os.path.join(ROOT, "tools/check.py")
SLICE = json.load(open(os.path.join(ROOT, "tools/slice.json")))
STEPS = (0, 1, 62, 63, SLICE["steps"] - 1)
CORPUS = os.path.join(ROOT, "tools/gpt_corpus.bin")
JOBS = 32  # runs are fsync-bound; the journal batches concurrent fsyncs
PJOBS = 6  # runs with worker processes are CPU-bound

# FAILURE_MODEL section 2: every role.
CATALOGUE = """init.s0_written init.s0_fsync init.s0_link init.objects_fsync init.genesis_written
init.genesis_fsync init.genesis_link init.c0_written init.c0_fsync init.c0_link init.commits_fsync
rec.locked rec.commits_fsynced rec.validated rec.tmp_cleaned rec.scratch_gc rec.objects_gc rec.side_effects
step.dispatched step.grads_read step.reduced commit.state_written commit.state_fsync commit.state_link
commit.objects_fsync commit.manifest_written commit.manifest_fsync commit.link commit.tmp_unlink
commit.commits_fsync step.side_effects step.scratch_gc step.control_applied
w.hello w.state_loaded w.shard_computed w.grad_written w.grad_link w.done_sent""".split()

Hit = collections.namedtuple("Hit", "k name t pid")


class Lab:
    """One work directory with a dataset and a golden run."""

    def __init__(self, work, model="mlp", **changes):
        os.makedirs(work, exist_ok=True)
        self.work = tempfile.mkdtemp(dir=work)
        self.model = model
        self.data = CORPUS if model == "gpt" else self.gen_data("data.bin", 7)
        self.cfg = self.config("config.json", **changes)
        self.golden = self.path("golden")
        self.extra, self.k = [], 1  # physical options of the runs under test
        ok(self.init(self.golden))
        # The GPT's scalar kernel is several times slower; its g1 cells cover it.
        self.golden_kernel = "avx2" if model == "gpt" else "scalar"
        ok(self.run(self.golden, kernel=self.golden_kernel, threads=1))
        self.commits = commits(self.golden)
        self.head = head(self.golden)

    def path(self, *parts):
        return os.path.join(self.work, *parts)

    def gen_data(self, name, seed):
        path = self.path(name)
        ok(sh([BIN, "gen-data", path, "--records", "4000", "--seed", str(seed)]))
        return path

    def config(self, name, **changes):
        cfg = json.loads(json.dumps(SLICE))
        for key, value in changes.items():
            (cfg["opt"] if key in cfg["opt"] else cfg)[key] = value
        path = self.path(name)
        with open(path, "w") as f:
            json.dump(cfg, f)
        return path

    def init(self, run, cfg=None, data=None, binary=BIN, env=None):
        return sh([binary, "init", run, "--config", cfg or self.cfg, "--data", data or self.data], env)

    def argv(self, run, cfg=None, data=None, binary=BIN, kernel="avx2", threads=1, extra=(), workers=None):
        mode = ["--inprocess"] if workers is None else ["--workers", str(workers)]
        return [binary, "run", run, "--config", cfg or self.cfg, "--data", data or self.data, *mode,
                "--kernel", kernel, "--threads", str(threads), *self.extra, *extra]

    def run(self, run, env=None, **kw):
        return sh(self.argv(run, **kw), env)

    def start(self, run, env=None, **kw):
        """A coordinator in its own process group, stderr in <run>.stderr."""
        with open(run + ".stderr", "a") as err:
            return subprocess.Popen(self.argv(run, **kw), env={**os.environ, **(env or {})},
                                    stdout=subprocess.DEVNULL, stderr=err, process_group=0)

    def copy(self, run, name):
        dst = self.path(name)
        shutil.copytree(run, dst)
        return dst

    def check(self, run, *args):
        return sh([sys.executable, CHECK, run, "--data", self.data, "--snapshot-every", str(self.k), *args])

    def count(self, command, name):
        """Failpoint hits of `command(env)`, in order."""
        log = self.path(name)
        ok(command({"THESEUS_FP_COUNT": "1", "THESEUS_FP_LOG": log}))
        with open(log) as f:
            return [Hit(int(k), n, int(t), int(p)) for k, n, t, p in (line.split() for line in f)]

    def physical(self, k=1, dual=False):
        """Sets the cadence and dual execution of the runs from here on."""
        self.k = k
        self.extra = (["--snapshot-every", str(k)] if k != 1 else []) + (["--dual-exec"] if dual else [])

    def verify_golden(self, run):
        """The run finished golden, passes the checker and emitted every t."""
        assert head(run) == self.head, "head differs from golden"
        assert commits(run) == self.commits, "commits differ from golden"
        ok(self.check(run))
        with open(os.path.join(run, "log/events.jsonl")) as f:
            seen = {int(t) for t in re.findall(r'"event":"committed","t":(\d+)', f.read())}
        missing = set(range(1, SLICE["steps"] + 1)) - seen
        assert not missing and max(seen) <= SLICE["steps"], "side effects missing for t=%s" % sorted(missing)[:5]


def sh(argv, env=None):
    return subprocess.run(argv, env={**os.environ, **(env or {})}, capture_output=True, text=True)


def ok(p):
    assert p.returncode == 0, "exit %d: %s\n%s%s" % (p.returncode, " ".join(p.args), p.stdout, p.stderr)
    return p


def killed(p):
    assert p.returncode == -9, "not killed (exit %d): %s\n%s" % (p.returncode, " ".join(p.args), p.stderr)


def commits(run):
    d = os.path.join(run, "commits")
    out = {}
    for n in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if re.fullmatch(r"[0-9]{10}\.json", n):
            with open(os.path.join(d, n), "rb") as f:
                out[int(n[:10])] = f.read()
    return out


def head(run):
    return ok(sh([BIN, "status", run])).stdout.split("hash=")[1].split()[0]


def is_prefix(lab, run):
    for t, b in commits(run).items():
        assert b == lab.commits[t], "commit %d after the crash is not golden" % t


def flip(path, at):
    with open(path, "r+b") as f:
        f.seek(at)
        byte = f.read(1)
        f.seek(at)
        f.write(bytes([byte[0] ^ 1]))


def golden(lab):
    heads = [lab.head]
    for i in range(2):
        run = lab.path("golden%d" % i)
        ok(lab.init(run))
        ok(lab.run(run, kernel=lab.golden_kernel, threads=1))
        heads.append(head(run))
    assert len(set(heads)) == 1, heads

    def loss(t):
        step = json.loads(lab.commits[t])["step"]
        return float.fromhex(to_hex(step["loss_sum"])) / step["tokens"]

    first, last = loss(1), loss(SLICE["steps"])
    need = 0.65 if lab.model == "gpt" else 0.5
    assert last <= need * first, (first, last)
    print("golden: 3/3 heads equal %s" % lab.head)
    print("learning: mean loss t=0 %.4f -> t=%d %.4f (ratio %.3f, need <= %g)"
          % (first, SLICE["steps"] - 1, last, last / first, need))


def to_hex(bits):
    import struct
    return struct.unpack("<f", struct.pack("<I", int(bits, 16)))[0].hex()


def matrix(lab):
    for kernel in ("scalar", "avx2"):
        for threads in (1, 2, 4):
            run = lab.path("m-%s-%d" % (kernel, threads))
            ok(lab.init(run))
            ok(lab.run(run, kernel=kernel, threads=threads))
            lab.verify_golden(run)
            print("matrix: kernel=%-6s threads=%d head=golden" % (kernel, threads))
    out = [ok(sh([BIN, "trace", lab.golden, "--data", lab.data, "--t", "300", "--shard", "2", "--kernel", k,
                  "--threads", n])).stdout for k, n in (("scalar", "1"), ("avx2", "4"))]
    assert out[0] == out[1] and len(out[0].splitlines()) > 10
    print("trace: %d op hashes identical for scalar/1 and avx2/4" % len(out[0].splitlines()))


def corrupt(lab):
    env = {"THESEUS_FP_COUNT": "0"}
    hits = lab.count(lambda e: lab.run(prepared(lab, "c-count"), env=e), "c-hits")
    at = next(h.k for h in hits if h.name == "step.grads_read" and h.t == 62)

    run = prepared(lab, "c-grad")
    killed(lab.run(run, env={**env, "THESEUS_FP": "coordinator:%d" % at}))
    scratch = os.path.join(run, "scratch")
    d = next(os.path.join(scratch, n) for n in os.listdir(scratch) if n != "tmp")
    flip(os.path.join(d, "0005.grad"), 500)
    ok(lab.run(run))
    lab.verify_golden(run)
    log = open(os.path.join(run, "log/events.jsonl")).read()
    assert '"event":"grad_rejected","t":62,"s":5' in log
    print("corrupt 1/3: flipped scratch grad rejected and recomputed, head=golden")

    run = lab.copy(lab.golden, "c-state")
    obj = json.loads(lab.commits[SLICE["steps"]])["state"]["object"]
    flip(os.path.join(run, "objects", obj), 100)
    p = lab.run(run)
    assert p.returncode == 5, p
    print("corrupt 2/3: flipped head state object -> exit 5 (%s)" % p.stderr.strip()[:60])

    run = lab.copy(lab.golden, "c-commit")
    path = os.path.join(run, "commits", "%010d.json" % 150)
    flip(path, len(lab.commits[150]) // 2)
    p = lab.run(run)
    assert p.returncode == 5, p
    print("corrupt 3/3: flipped commit record -> exit 5 (%s)" % p.stderr.strip()[:60])

    # R5: the head has no child hash, so only re-execution can see this one.
    run = lab.copy(lab.golden, "c-head")
    path = os.path.join(run, "commits", "%010d.json" % SLICE["steps"])
    c = json.loads(lab.commits[SLICE["steps"]])
    c["step"]["loss_sum"] = "0x%08x" % (int(c["step"]["loss_sum"], 16) ^ 1)
    with open(path, "wb") as f:
        f.write(json.dumps(c, separators=(",", ":")).encode())
    p = lab.run(run)
    assert p.returncode == 5 and "re-execution" in p.stderr, p
    assert '"event":"alarm","code":5' in events(run)
    print("corrupt head step record (canonical): exit 5 by re-execution, alarm event logged")


def prepared(lab, name):
    run = lab.path(name)
    ok(lab.init(run))
    return run


def g9(lab):
    other = lab.gen_data("other.bin", 8)
    cases = {
        "B": dict(cfg=lab.config("B.json", batch=128)),
        "L": dict(cfg=lab.config("L.json", shards=4)),
        "lr": dict(cfg=lab.config("lr.json", lr=0.02)),
        "T": dict(cfg=lab.config("T.json", steps=301)),
        "seed": dict(cfg=lab.config("seed.json", seed=43)),
        "dataset": dict(data=other),
    }
    for name, change in cases.items():
        run = lab.copy(lab.golden, "g9-" + name)
        before = snapshot(run)
        p = lab.run(run, **change)
        assert p.returncode == 2 and snapshot(run) == before, (name, p)
        p = lab.init(run, **change)
        assert p.returncode == 2 and snapshot(run) == before, ("init " + name, p)
        print("g9: changed %-7s -> run exit 2, init exit 2, store unchanged" % name)


def snapshot(run):
    out = []
    for d, _, files in os.walk(run):
        out += [(os.path.join(d, f), os.path.getsize(os.path.join(d, f))) for f in files]
    return sorted(out)


def syscalls(lab, binary, name):
    """The store's writes, fsyncs, links and unlinks while committing t=1 and t=2."""
    cfg = lab.config("two.json", steps=2, warmup=1)
    run, trace = lab.path(name), lab.path(name + ".strace")
    ok(lab.init(run, cfg=cfg, binary=binary))
    ok(sh(["strace", "-f", "-y", "-o", trace, "-e",
           "trace=openat,write,fsync,fdatasync,link,linkat,rename,renameat,renameat2,unlink,unlinkat",
           binary, "run", run, "--config", cfg, "--data", lab.data, "--inprocess"]))
    run = os.path.realpath(run)

    def store_name(path):
        m = re.match(re.escape(run) + r"/(tmp|objects|commits)(/.*)?$", path)
        if not m:
            return None
        return m.group(1) + ("/*" if m.group(2) not in (None, "/") else "/")

    events, opens = [], []
    for line in open(trace):
        call = re.search(r"\b(openat|write|fsync|fdatasync|link|linkat|rename\w*|unlink|unlinkat)\((.*)", line)
        if not call:
            continue
        kind, rest = call.groups()
        if kind == "openat":
            m = re.search(r'"([^"]*)", ([A-Z_|]+)', rest)
            if m and store_name(m.group(1)) and ("O_WRONLY" in m.group(2) or "O_RDWR" in m.group(2)):
                opens.append((store_name(m.group(1)), m.group(2)))
            continue
        if kind in ("write", "fsync", "fdatasync"):
            m = re.match(r"\d+<([^>]*)>", rest)
            names = [store_name(m.group(1) + ("/" if os.path.isdir(m.group(1)) else ""))] if m else []
        else:
            names = [store_name(p) for p in re.findall(r'"([^"]*)"', rest)]
        if names and all(names):
            event = (kind.replace("linkat", "link").replace("unlinkat", "unlink"), *[n.rstrip("/") for n in names])
            if not (kind == "write" and events and events[-1] == event):
                events.append(event)
    return events, opens


ONE_COMMIT = [
    ("write", "tmp/*"), ("fsync", "tmp/*"), ("link", "tmp/*", "objects/*"), ("unlink", "tmp/*"), ("fsync", "objects"),
    ("write", "tmp/*"), ("fsync", "tmp/*"), ("link", "tmp/*", "commits/*"), ("unlink", "tmp/*"), ("fsync", "commits"),
]


def strace(lab):
    events, opens = syscalls(lab, BIN, "strace")
    # Recovery's one protocol-reader fsync, then exactly two commits.
    assert events == [("fsync", "commits")] + ONE_COMMIT * 2, events
    assert opens and all(d == "tmp/*" and "O_EXCL" in flags for d, flags in opens), opens
    print("strace: 2 commits match the I1 order exactly (%d events); every write-mode open is tmp/ with O_EXCL" % len(events))


def writes(lab):
    """`init` and a run with workers create, change or delete nothing outside the run."""
    run, trace = lab.path("writes"), lab.path("writes.strace")
    mutating = "openat,open,creat,mkdir,mkdirat,link,linkat,symlink,symlinkat,rename,renameat,renameat2,unlink,unlinkat,rmdir,truncate"
    seen = 0
    for i, argv in enumerate(([BIN, "init", run, "--config", lab.cfg, "--data", lab.data], lab.argv(run, workers=4))):
        ok(sh(["strace", "-f", "-y", "-o", trace + str(i), "-e", "trace=" + mutating, *argv]))
        for line in open(trace + str(i)):
            call = re.search(r"^\d+\s+(\w+)\((.*)", line)
            if not call:
                continue
            kind, rest = call.groups()
            if kind.startswith("open") and not re.search(r"O_WRONLY|O_RDWR|O_CREAT|O_TRUNC", rest):
                continue
            paths = re.findall(r'"([^"]*)"', rest)
            assert paths, line
            for path in paths:
                seen += 1
                # The parent fsync in create_dirs opens read-only, so it is not listed here.
                assert path == run or path.startswith(run + "/"), "outside the run directory: " + line
    assert seen > 1000, seen
    print("writes: %d created/written/linked/deleted paths in init + a 4-worker run, all under the run directory" % seen)


def oracle(lab):
    run = prepared(lab, "oracle")
    ok(lab.run(run, extra=["--keep-all-objects"]))
    lab.verify_golden(run)
    print(ok(sh([sys.executable, os.path.join(ROOT, "tools/oracle_f64.py"), run, "--data", lab.data])).stdout, end="")


def selftest(lab):
    print(ok(lab.check(lab.golden, "--selftest")).stdout, end="")


def thin(lab, hits):
    """The GPT hits a name once per tensor written, thousands per step: keep the first,
    middle and last of each (name, step). The MLP keeps every hit."""
    if lab.model != "gpt":
        return hits
    at = collections.defaultdict(list)
    for h in hits:
        at[h.name, h.t].append(h)
    return sorted({h for v in at.values() for h in (v[0], v[len(v) // 2], v[-1])})


def crash_case(lab, name, k):
    """Kill at coordinator hit k, restart clean, require golden."""
    run = prepared(lab, name)
    killed(lab.run(run, env={"THESEUS_FP": "coordinator:%d" % k}))
    is_prefix(lab, run)
    ok(lab.run(run))
    lab.verify_golden(run)
    shutil.rmtree(run)


def init_case(lab, k):
    run = lab.path("i-%d" % k)
    killed(lab.init(run, env={"THESEUS_FP": "init:%d" % k}))
    is_prefix(lab, run)
    ok(lab.init(run))
    ok(lab.run(run))
    lab.verify_golden(run)
    shutil.rmtree(run)


def recovery_cases(lab, i, crash):
    """Crash in a step, then crash recovery at each of its failpoints."""
    base = prepared(lab, "r%d" % i)
    killed(lab.run(base, env={"THESEUS_FP": "coordinator:%d" % crash.k}))
    probe = lab.copy(base, "r%d-probe" % i)
    hits = lab.count(lambda e: lab.run(probe, env=e), "r%d-hits" % i)
    rec = thin(lab, [h for h in hits if h.name.startswith("rec.")])
    for h in rec:
        run = lab.copy(base, "r%d-%d" % (i, h.k))
        killed(lab.run(run, env={"THESEUS_FP": "coordinator:%d" % h.k}))
        is_prefix(lab, run)
        ok(lab.run(run))
        lab.verify_golden(run)
        shutil.rmtree(run)
    shutil.rmtree(base)
    shutil.rmtree(probe)
    return [h.name for h in rec]


def failpoints(lab):
    init_hits = lab.count(lambda e: lab.init(lab.path("count-init"), env=e), "hits-init")
    run_hits = lab.count(lambda e: lab.run(prepared(lab, "count-run"), env=e), "hits-run")
    fresh = [h for h in run_hits if h.name.startswith("rec.")]
    step = [h for h in run_hits if h.t in STEPS and not h.name.startswith("rec.")]

    # Crashes that leave recovery something to do, in each chosen step.
    before = []
    for t in STEPS:
        at = {}
        for h in step:
            if h.t == t:
                at.setdefault(h.name, []).append(h)
        before += [at["w.grad_link"][3], at["commit.state_link"][0], at["commit.manifest_written"][0],
                   at["commit.link"][0], at["commit.commits_fsync"][0]]

    total = len(init_hits) + len(fresh) + len(step)
    init_hits, fresh, step = thin(lab, init_hits), thin(lab, fresh), thin(lab, step)
    print("failpoints: %d of %d hits selected, plus %d crashes followed by crashes in recovery"
          % (len(init_hits) + len(fresh) + len(step), total, len(before)), flush=True)
    hit, failures, done = set(), [], collections.Counter()
    with cf.ThreadPoolExecutor(JOBS) as pool:
        jobs = {}
        for h in init_hits:
            jobs[pool.submit(init_case, lab, h.k)] = ("init", h.name, h)
        for h in fresh + step:
            jobs[pool.submit(crash_case, lab, "s-%d" % h.k, h.k)] = ("fresh-recovery" if h in fresh else "step", h.name, h)
        for i, h in enumerate(before):
            jobs[pool.submit(recovery_cases, lab, i, h)] = ("recovery-after-crash", None, h)
        for n, job in enumerate(cf.as_completed(jobs), 1):
            if n % 50 == 0:
                print("failpoints: %d/%d jobs, %d failed" % (n, len(jobs), len(failures)), flush=True)
            group, name, h = jobs[job]
            try:
                names = job.result()
            except Exception as e:  # report every failing point, not only the first
                failures.append("%s %s: %s" % (group, h, str(e)[:400]))
                continue
            if name:
                names = [name]
            else:
                hit.add(h.name)
            hit.update(names)
            done[group] += len(names)
    for f in failures[:10]:
        print("FAIL", f)
    missing = [n for n in CATALOGUE if n not in hit]
    print("failpoints: %d crash points recovered to golden %s; %d failed; steps %s"
          % (sum(done.values()), dict(done), len(failures), list(STEPS)))
    workers, names = worker_failpoints(lab)
    hit.update(names)
    missing = [n for n in CATALOGUE if n not in hit]
    print("coverage: %d/%d catalogue names killed at; missing: %s" % (len(CATALOGUE) - len(missing), len(CATALOGUE), missing or "none"))
    assert not failures and not missing and not workers


def events(run):
    with open(os.path.join(run, "log/events.jsonl")) as f:
        return f.read()


def logs(run, prefix):
    d = os.path.join(run, "log")
    return "".join(open(os.path.join(d, n)).read() for n in sorted(os.listdir(d)) if n.startswith(prefix))


def control(run, workers, coordinator):
    """Atomically writes control.json; workers is [(kernel, threads)]."""
    value = {"workers": [{"kernel": k, "threads": n} for k, n in workers], "coordinator_kernel": coordinator}
    with open(run + ".control", "w") as f:
        json.dump(value, f)
    os.replace(run + ".control", os.path.join(run, "control.json"))


def children(pid):
    out = []
    try:
        for tid in os.listdir("/proc/%d/task" % pid):
            with open("/proc/%d/task/%s/children" % (pid, tid)) as f:
                out += map(int, f.read().split())
    except OSError:
        pass
    return out


def state(pid):
    try:
        with open("/proc/%d/stat" % pid) as f:
            return f.read().rsplit(")", 1)[1].split()[0]
    except OSError:
        return None


def send(pid, sig):
    try:
        os.kill(pid, sig)
    except ProcessLookupError:
        pass


def until(what, timeout=60):
    deadline = time.monotonic() + timeout
    while True:
        got = what()
        if got:
            return got
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.001)


def stopped(p):
    """Waits for the coordinator to SIGSTOP itself at a failpoint."""
    def look():
        pid, status = os.waitpid(p.pid, os.WNOHANG | os.WUNTRACED)
        if pid:
            assert os.WIFSTOPPED(status), "exited %d instead of stopping" % os.waitstatus_to_exitcode(status)
        return pid
    until(look, 120)


def finish(p, run, code=0):
    assert p.wait(timeout=900) == code, "exit %d: %s" % (p.returncode, open(run + ".stderr").read()[-600:])


def head_t(run):
    return max((int(n[:10]) for n in os.listdir(os.path.join(run, "commits")) if n.endswith(".json")), default=0)


def parallel(jobs, width):
    """Runs every job; raises with all failures."""
    failures, results = [], []
    with cf.ThreadPoolExecutor(width) as pool:
        running = {pool.submit(f, *a): a for f, *a in jobs}
        for job in cf.as_completed(running):
            try:
                results.append(job.result())
            except Exception as e:
                failures.append("%s: %s" % (running[job], str(e)[:600]))
    for f in failures[:5]:
        print("FAIL", f)
    return results, failures


def worker_case(lab, name, k, width):
    run = prepared(lab, name)
    ok(lab.run(run, env={"THESEUS_FP": "worker:%d" % k}, workers=width))
    assert '"status":"signal: 9' in events(run), "no worker died at hit %d" % k
    lab.verify_golden(run)
    shutil.rmtree(run)


def worker_failpoints(lab):
    """TESTING 4.1 for the worker role: kill the worker, the run must finish golden."""
    hits = lab.count(lambda e: lab.run(prepared(lab, "count-w1"), env=e, workers=1), "hits-w1")
    hits = thin(lab, [h for h in hits if h.name.startswith("w.") and h.t in (-1, *STEPS)])
    jobs = [(worker_case, lab, "w-%d" % h.k, h.k, 1) for h in hits]
    # A sample with a pool: the first of four workers dies, three carry on.
    jobs += [(worker_case, lab, "w4-%d" % k, k, 4) for k in (1, 2, 3, 4, 5, 6)]
    _, failures = parallel(jobs, PJOBS)
    names = collections.Counter(h.name for h in hits)
    print("worker failpoints: %d crash points (W=1) + 6 (W=4), %d failed; %s" % (len(hits), len(failures), dict(names)))
    return failures, set(names)


MIXES = {"scalar": lambda w: ["scalar"] * w, "avx2": lambda w: ["avx2"] * w,
         "alternating": lambda w: [("scalar", "avx2")[i % 2] for i in range(w)]}


def cell(lab, binary, i, w, mix, threads, label):
    run = lab.path("%s-%d" % (label, i))
    ok(lab.init(run))
    coordinator = ("scalar", "avx2")[i % 2]
    kernels = MIXES[mix](w)
    control(run, [(k, threads) for k in kernels], coordinator)
    ok(lab.run(run, binary=binary, workers=w, kernel=coordinator, threads=threads))
    lab.verify_golden(run)
    want = '"workers":%d,"kernels":"%s","coordinator":"%s"' % (w, ",".join(kernels), coordinator)
    assert want in events(run) and events(run).count('"event":"spawn"') == w
    counted = (logs(run, "workers-") + events(run)).count('"publish_identical"')
    shutil.rmtree(run)
    return counted


def schedule(lab, binary, name, hits, start, changes, coordinator):
    """Applies control.json exactly at the given steps: the coordinator stops
    itself after the previous step's GC, just before it reads the file."""
    run = prepared(lab, name)
    control(run, start, coordinator)
    at = {h.t + 1: h.k for h in hits if h.name == "step.scratch_gc"}
    spec = "coordinator:%s:stop" % ",".join(str(at[t]) for t in sorted(changes))
    p = lab.start(run, binary=binary, env={"THESEUS_FP": spec}, workers=len(start), kernel=coordinator)
    for t in sorted(changes):
        stopped(p)
        assert head_t(run) == t
        control(run, *changes[t])
        send(p.pid, signal.SIGCONT)
    finish(p, run)
    lab.verify_golden(run)
    applied = [(int(t), int(w), k, c) for t, w, k, c in re.findall(
        r'"event":"control","t":(\d+),"workers":(\d+),"kernels":"([a-z0-9,]+)","coordinator":"(\w+)"', events(run))]
    assert [a[0] for a in applied] == [0, *sorted(changes)], applied
    counted = (logs(run, "workers-") + events(run)).count('"publish_identical"')
    print("  %s: coordinator %s, golden; applied (t, W, coordinator) %s"
          % (name, coordinator, [(t, w, c) for t, w, _, c in applied]))
    shutil.rmtree(run)
    return counted


def g1_gpt(lab):
    """PLAN M5 acceptance 3: the reduced grid, coordinator and workers on one kernel."""
    started = time.monotonic()
    for i, (kernel, w) in enumerate((k, w) for k in ("scalar", "avx2") for w in (1, 3, 8)):
        run = prepared(lab, "g1-%d" % i)
        control(run, [(kernel, 1)] * w, kernel)
        t0 = time.monotonic()
        ok(lab.run(run, workers=w, kernel=kernel))
        lab.verify_golden(run)
        want = '"workers":%d,"kernels":"%s","coordinator":"%s"' % (w, ",".join([kernel] * w), kernel)
        assert want in events(run) and events(run).count('"event":"spawn"') == w
        steps = [(float(s), float(c)) for s, c in re.findall(r'"step_ms":([0-9.]+),"commit_ms":([0-9.]+)', events(run))]
        step, commit = [statistics.median(x) for x in zip(*steps)]
        print("g1 gpt: W=%d kernel=%-6s head=golden %.0f s, median step_ms=%.0f commit_ms=%.0f"
              % (w, kernel, time.monotonic() - t0, step, commit), flush=True)
        shutil.rmtree(run)
    print("g1 gpt: 6/6 cells golden (W 1,3,8 x scalar,avx2); %.0f s" % (time.monotonic() - started))


def smoke(lab):
    """CI: golden reproduced by three worker processes, check.py OK, O3 at t=0."""
    run = prepared(lab, "smoke")
    ok(lab.run(run, workers=3))
    lab.verify_golden(run)
    full = lab.path("keep")
    ok(lab.init(full))
    ok(lab.run(full, extra=["--keep-all-objects"]))
    print(ok(sh([sys.executable, os.path.join(ROOT, "tools/oracle_f64.py"), full, "--data", lab.data, "--t", "0"])).stdout, end="")
    print("smoke gpt: %d steps, 3 workers head=golden %s, check.py OK" % (SLICE["steps"], lab.head))


def g1(lab, binary=BIN, label="g1"):
    """TESTING section 3. Returns the number of publish_identical events."""
    if lab.model == "gpt":
        return g1_gpt(lab)
    started = time.monotonic()
    cells = [(w, mix, n) for w in (1, 2, 3, 4, 5, 8, 12) for mix in MIXES for n in (1, 2, 4)]
    counted, failures = parallel([(cell, lab, binary, i, *c, label) for i, c in enumerate(cells)], PJOBS)
    print("%s: %d/%d cells golden (W 1,2,3,4,5,8,12 x 3 kernel mixes x threads 1,2,4; coordinator kernel alternates)"
          % (label, len(counted), len(cells)))
    hits = lab.count(lambda e: lab.run(prepared(lab, label + "-count"), env=e, workers=4), label + "-hits")
    total = sum(counted)
    for c in ("scalar", "avx2"):
        other = {"scalar": "avx2", "avx2": "scalar"}[c]
        w = lambda n, k="scalar": [(k, 1)] * n
        total += schedule(lab, binary, "%s-wsched-%s" % (label, c), hits, w(4),
                          {50: (w(2), c), 120: (w(8), c), 200: (w(3), c)}, c)
        total += schedule(lab, binary, "%s-switch-%s" % (label, c), hits, w(4),
                          {150: (w(4, "avx2"), other)}, c)
    assert not failures
    print("%s: schedules 4/4 golden; publish_identical total %d; %.0f s" % (label, total, time.monotonic() - started))
    return total


def dup(lab):
    """PLAN M3 item 6: the matrix with shard_timeout = 0."""
    total = g1(lab, build_nc("inject-dup"), "dup")
    assert total > 0
    print("dup: publish_identical=%d > 0, no exit 4" % total)


def demo(lab, seed=1):
    """PLAN M3 item 2, in one run."""
    rng = random.Random(seed)
    run = prepared(lab, "demo")
    w = lambda n, k: [(k, 1)] * n
    changes = [(50, w(2, "scalar"), "scalar"), (120, w(8, "scalar"), "scalar"), (150, w(8, "avx2"), "scalar"),
               (200, w(3, "avx2"), "avx2")]
    control(run, w(4, "scalar"), "scalar")
    p = lab.start(run, workers=4, kernel="scalar")
    killed_workers = killed_coordinators = 0
    started = time.monotonic()
    # Kill at random committed steps, not at wall-clock times: a fast disk must not mean fewer kills.
    kill_at = sorted(rng.sample(range(5, 285), 8))
    while p.poll() != 0:
        if p.returncode is not None:
            assert p.returncode == -9, open(run + ".stderr").read()[-600:]
            p = lab.start(run, workers=4, kernel="scalar")
        if changes and head_t(run) >= changes[0][0]:
            control(run, *changes.pop(0)[1:])
        if kill_at and head_t(run) >= kill_at[0]:
            kill_at.pop(0)
            victim = rng.choice([p.pid, *children(p.pid)])
            if victim == p.pid:
                p.kill()
                p.wait()
                killed_coordinators += 1
            else:
                send(victim, signal.SIGKILL)
                killed_workers += 1
        time.sleep(0.001)
    took = time.monotonic() - started
    lab.verify_golden(run)
    applied = re.findall(r'"event":"control","t":(\d+),"workers":(\d+),"kernels":"(\w+)[a-z0-9,]*","coordinator":"(\w+)"', events(run))
    seen = list(dict.fromkeys((int(n), k, c) for _, n, k, c in applied))
    assert [(4, "scalar", "scalar"), (2, "scalar", "scalar"), (8, "scalar", "scalar"), (8, "avx2", "scalar"),
            (3, "avx2", "avx2")] == seen, seen
    first = {}
    for t, n, k, c in applied:
        first.setdefault((int(n), k, c), int(t))
    assert not changes and killed_workers + killed_coordinators >= 3
    print("demo: head=%s = golden in %.1f s; kill -9: %d coordinator, %d worker" % (head(run), took, killed_coordinators, killed_workers))
    print("demo: (W, worker kernel, coordinator kernel) first applied at t: %s" % first)


WINDOW = {"commit.state_written", "commit.state_fsync", "commit.state_link", "commit.objects_fsync",
          "commit.manifest_written", "commit.manifest_fsync", "commit.link", "commit.tmp_unlink"}


def campaign_run(lab, name, rng, duration, scheduled):
    """One random-fault run (TESTING 4.2). Returns the events delivered."""
    run = prepared(lab, name)
    log = run + ".hits"
    env = {"THESEUS_FP_COUNT": "1", "THESEUS_FP_LOG": log}
    w = lambda n, k: [(k, 1)] * n
    changes = []
    if scheduled:
        control(run, w(4, "scalar"), "scalar")
        at = lambda t: t * SLICE["steps"] // 300  # the slice's schedule, scaled to T
        changes = [(at(50), w(2, "scalar"), "scalar"), (at(120), w(8, "scalar"), "scalar"), (at(150), w(8, "avx2"), "avx2"),
                   (at(200), w(3, "avx2"), "avx2")]
    todo = sorted((rng.uniform(0, duration), rng.choices(("worker", "coordinator", "all", "stop"), (40, 30, 10, 20))[0])
                  for _ in range(rng.randint(1, 5))) if duration else []
    seen, wake = collections.Counter(), []
    p = lab.start(run, env=env, workers=4)
    started = time.monotonic()
    while p.poll() != 0:
        if p.returncode is not None:
            assert p.returncode == -9, "exit %d: %s" % (p.returncode, open(run + ".stderr").read()[-600:])
            p = lab.start(run, env=env, workers=4)
        now = time.monotonic() - started
        assert now < 3 * duration + 120, "hang"
        if changes and head_t(run) >= changes[0][0]:
            control(run, *changes.pop(0)[1:])
        for at, pid in [x for x in wake if x[0] <= now]:
            wake.remove((at, pid))
            send(pid, signal.SIGCONT)
        if todo and todo[0][0] <= now:
            kind = todo.pop(0)[1]
            workers = children(p.pid)
            if kind in ("coordinator", "all"):
                p.kill()
                for pid in workers if kind == "all" else []:
                    send(pid, signal.SIGKILL)
                p.wait()
                last = None
                with open(log) as f:
                    for line in f:
                        part = line.split()
                        if int(part[3]) == p.pid:
                            last = part[1]
                seen["coordinator_kills"] += 1
                seen["in_window"] += last in WINDOW
            elif not workers:
                continue
            elif kind == "worker":
                send(rng.choice(workers), signal.SIGKILL)
            else:
                pid = rng.choice(workers)
                send(pid, signal.SIGSTOP)
                wake.append((now + rng.uniform(0.1, 3), pid))
            seen[kind] += 1
        time.sleep(0.001)
    took = time.monotonic() - started
    for _, pid in wake:
        send(pid, signal.SIGCONT)
    lab.verify_golden(run)
    shutil.rmtree(run)
    os.remove(log)
    os.remove(run + ".stderr")
    seen["ms"] = int(1000 * took)
    return seen


def campaign(lab, runs=300, seed=1):
    started = time.monotonic()
    width = 3 if lab.model == "gpt" else PJOBS  # a GPT run keeps several cores busy
    base, failures = parallel([(campaign_run, lab, "base-%d" % i, random.Random(i), 0, False) for i in range(width)], width)
    assert not failures
    duration = statistics.median(s["ms"] for s in base) / 1000
    print("campaign: %d runs, seed %d, event times uniform in [0, %.2f s] (median clean run at this load)" % (runs, seed, duration))
    jobs = [(campaign_run, lab, "k-%d" % i, random.Random(seed * 100000 + i), duration, i % 2 == 1) for i in range(runs)]
    results, failures = parallel(jobs, width)
    total = sum(results, collections.Counter())
    fraction = total["in_window"] / max(total["coordinator_kills"], 1)
    print("campaign: %d/%d golden (%d with the W schedule and kernel switch); events delivered: worker kill %d, "
          "coordinator kill %d, kill all %d, stop/cont %d" % (len(results), runs, runs // 2, total["worker"],
                                                              total["coordinator"], total["all"], total["stop"]))
    print("campaign: %d of %d coordinator kills inside commit.state_written..commit.commits_fsync = %.1f%% (need >= 10%%); %.0f s"
          % (total["in_window"], total["coordinator_kills"], 100 * fraction, time.monotonic() - started))
    # The commit-window share is M3's requirement on the slice; for the GPT it is only reported.
    assert not failures and len(results) == runs and (fraction >= 0.10 or lab.model == "gpt")


def zombie(lab):
    run = prepared(lab, "zombie")
    hits = lab.count(lambda e: lab.run(prepared(lab, "zombie-count"), env=e, workers=2), "zombie-hits")
    worker = next(h.pid for h in hits if h.name == "w.hello")
    k = next(h.k for h in hits if h.pid == worker and h.name == "w.shard_computed" and h.t == 20)
    a = lab.start(run, env={"THESEUS_FP": "worker:%d:stop" % k}, workers=2)
    z = until(lambda: next((c for c in children(a.pid) if state(c) == "T"), None))
    # Keeps A's process group from being orphaned (which would SIGHUP the zombie).
    anchor = subprocess.Popen(["sleep", "600"], process_group=a.pid)
    a.kill()
    a.wait()
    stuck = head_t(run)
    old = hashlib.sha256(commits(run)[stuck]).hexdigest()
    # Recovery hits depend on what is on disk, so B's indices come from a copy.
    probe = lab.copy(run, "zombie-probe")
    later = lab.count(lambda e: lab.run(probe, env=e, workers=2), "zombie-probe-hits")
    at = next(h.k for h in later if h.name == "step.scratch_gc" and h.t == stuck + 2)
    b = lab.start(run, env={"THESEUS_FP": "coordinator:%d:stop" % at}, workers=2)
    stopped(b)  # it got the lock while the zombie lives
    assert head_t(run) == stuck + 3 and state(z) == "T"
    send(z, signal.SIGCONT)
    until(lambda: state(z) in (None, "Z"))
    path = os.path.join(run, "scratch", old)
    published = [l for l in logs(run, "workers-%d" % a.pid).splitlines() if '"pid":%d,' % z in l and old in l]
    assert published and os.path.isdir(path), "the zombie did not publish"
    send(b.pid, signal.SIGCONT)
    finish(b, run)
    anchor.kill()
    anchor.wait()
    lab.verify_golden(run)
    print("zombie: stopped pid %d at t=%d, coordinator killed and restarted, resumed at head t=%d" % (z, stuck, stuck + 3))
    print("zombie: late publish %s; head=golden" % published[-1])


def fuzz(lab):
    binary = build_nc("inject-msgfuzz")
    clean = lab.path("fuzz-clean")
    ok(lab.init(clean))
    started = time.monotonic()
    ok(lab.run(clean, workers=4))
    base = time.monotonic() - started
    run = prepared(lab, "fuzz")
    p = lab.start(run, binary=binary, workers=4)
    started = time.monotonic()
    finish(p, run)
    took = time.monotonic() - started
    lab.verify_golden(run)
    # A lost `done` must cost a store poll, not the 1 s shard timeout (300 steps).
    assert took < 60, took
    print("fuzz: drop/duplicate/delay 20%% each + 5%% wrong s: golden, no deadlock; %.1f s vs %.1f s clean "
          "(%.0fx step-time inflation), %d duplicate dispatches"
          % (took, base, took / base, events(run).count('"dup_dispatch"')))


def two(lab):
    binary = build_nc("inject-lock")
    run = prepared(lab, "two")
    a, b = [lab.start(run, binary=binary, workers=2, kernel=k, extra=["--no-lock-unsafe"]) for k in ("avx2", "scalar")]
    finish(a, run)
    finish(b, run)
    lab.verify_golden(run)
    out = events(run)
    assert '"alarm"' not in out
    counts = [logs(run, "workers-%d" % p.pid).count('"publish_identical"')
              + out.count('"commit":true,"pid":%d}' % p.pid) for p in (a, b)]
    assert min(counts) > 0, counts
    print("two coordinators (no lock, no GC): both exit 0, golden, publish_identical A=%d B=%d, no exit 4" % tuple(counts))


def refused(lab, run):
    started = time.monotonic()
    p = lab.run(run, workers=2)
    took = time.monotonic() - started
    assert p.returncode == 2 and took < 1, (took, p)
    return took


def exclusivity(lab):
    run = prepared(lab, "excl")
    a = lab.start(run, workers=4)
    until(lambda: head_t(run) >= 5)
    took = refused(lab, run)
    assert a.poll() is None, "A had already finished"
    finish(a, run)
    lab.verify_golden(run)
    print("lock exclusivity: B exit 2 in %.3f s while A runs; A golden" % took)


def paused(lab):
    hits = lab.count(lambda e: lab.run(prepared(lab, "paused-count"), env=e, workers=2), "paused-hits")
    at = next(h.k for h in hits if h.name == "step.reduced" and h.t == 100)
    run = prepared(lab, "paused")
    a = lab.start(run, env={"THESEUS_FP": "coordinator:%d:stop" % at}, workers=2)
    stopped(a)
    took = refused(lab, run)
    a.kill()  # its workers are alive and hold no lock fd
    a.wait()
    ok(lab.run(run, workers=2))
    lab.verify_golden(run)
    print("paused holder: B exit 2 in %.3f s; after SIGKILL of A, B takes the lock and finishes golden" % took)


def enospc(lab):
    """FAILURE_MODEL rows 10 and 11, with RLIMIT_FSIZE (EFBIG) instead of a full disk."""
    for limit, what, width in ((20000, "state object (31584 B)", 2), (8000, "scratch grad (10660 B)", 2), (20000, "state object, in-process", None)):
        run = prepared(lab, "enospc-%d-%s" % (limit, width))

        def cap():
            signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
            resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit))

        p = subprocess.run(lab.argv(run, workers=width), capture_output=True, text=True, preexec_fn=cap)
        assert p.returncode == 1 and "retry 3 of 3" in p.stderr, p
        assert max(commits(run)) == 0 and events(run).count('"io_retry"') == 3
        ok(lab.run(run, workers=width))
        lab.verify_golden(run)
        print("enospc: %s over RLIMIT_FSIZE=%d -> 3 retries, exit 1, no commit; resume golden" % (what, limit))


def fulllog(lab):
    """Rows 10-11 when the log cannot be written either: still 3 retries, no panic."""
    run = prepared(lab, "fulllog")

    def cap():
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        resource.setrlimit(resource.RLIMIT_FSIZE, (20000, 20000))

    # The 1st and 2nd log writes (recovered, committed t=0) succeed; every later one is ENOSPC.
    argv = ["strace", "-f", "-o", "/dev/null", "-P", os.path.join(run, "log/events.jsonl"),
            "-e", "trace=write", "-e", "inject=write:error=ENOSPC:when=3+", *lab.argv(run, workers=2)]
    p = subprocess.run(argv, capture_output=True, text=True, preexec_fn=cap)
    assert p.returncode == 1 and "retry 3 of 3" in p.stderr, p
    assert max(commits(run)) == 0
    ok(lab.run(run, workers=2))
    lab.verify_golden(run)
    print("enospc: log writes ENOSPC too (strace inject) -> still 3 retries, exit 1, no commit; resume golden")


def targeted(lab):
    for f in (exclusivity, paused, zombie, two, enospc, fulllog, fuzz):
        f(lab)
        sys.stdout.flush()


def cost(lab):
    run = prepared(lab, "cost")
    ok(lab.run(run, workers=4))
    ok(lab.run(run, workers=4))  # recovery of a full chain
    out = events(run)
    steps = [(float(s), float(c)) for s, c in re.findall(r'"step_ms":([0-9.]+),"commit_ms":([0-9.]+)', out)]
    recovery = [float(x) for x in re.findall(r'"recovery_ms":([0-9.]+)', out)]
    step, commit = [statistics.median(x) for x in zip(*steps)]
    print("cost (4 workers, avx2, medians of %d steps): step_ms=%.2f commit_ms=%.2f commit_ms/step_ms=%.2f"
          % (len(steps), step, commit, commit / step))
    print("cost: recovery_ms fresh=%.1f, over %d commits=%.1f" % (recovery[0], SLICE["steps"] + 1, recovery[1]))


def build_nc(feature):
    target = os.path.join(ROOT, "target/nc", feature)
    ok(subprocess.run(["cargo", "build", "--release", "-p", "theseus", "--features", feature, "--target-dir", target],
                      cwd=ROOT, capture_output=True, text=True))
    return os.path.join(target, "release/theseus")


def nc9(lab):
    """NC-9: beta powers reset on recovery. The checker must flag it; the normal build must not."""
    hits = lab.count(lambda e: lab.run(prepared(lab, "nc9-count"), env=e), "nc9-hits")
    at = next(h.k for h in hits if h.name == "step.reduced" and h.t == 62)
    binary = build_nc("inject-beta-reset")
    for label, restart in (("NC-9", binary), ("normal", BIN)):
        run = prepared(lab, "nc9-" + label)
        killed(lab.run(run, env={"THESEUS_FP": "coordinator:%d" % at}))
        ok(lab.run(run, binary=restart))
        out = lab.check(run, "--golden", lab.golden).stdout.strip()
        if label == "NC-9":
            assert out == "DIVERGENCE t=63 field=opt class=commit/recovery", out
            print("NC-9 beta reset: %s; checker: '%s'" % (out, lab.check(run).stdout.splitlines()[0]))
        else:
            assert out.startswith("identical"), out
            print("NC-9 positive (normal build, same crash): %s" % out)


def nc(lab):
    hits = lab.count(lambda e: lab.run(prepared(lab, "nc-count"), env=e), "nc-hits")

    def index(name, t):
        return next(h.k for h in hits if h.name == name and h.t == t)

    def crashed(name, k, binary=BIN):
        run = prepared(lab, name)
        killed(lab.run(run, binary=binary, env={"THESEUS_FP": "coordinator:%d" % k}))
        return run

    # NC-1: in-place commit, found by enumerated crashes + checker.
    binary = build_nc("inject-inplace-commit")
    probe = lab.count(lambda e: lab.run(prepared(lab, "nc1-count"), binary=binary, env=e), "nc1-hits")
    points = [h for h in probe if h.name.startswith("commit.") and h.t in (0, 1, 62)]
    detected = []
    for h in points:
        run = crashed("nc1-%d" % h.k, h.k, binary)
        p = lab.check(run)
        if p.returncode and re.search("missing state object|torn|object hash mismatch", p.stdout):
            detected.append((h, p.stdout.splitlines()[0], lab.run(run, binary=binary).returncode))
    assert detected
    print("NC-1 in-place commit: checker detects %d of %d commit crash points, e.g. %s t=%d: '%s', restart exit %d"
          % (len(detected), len(points), detected[0][0].name, detected[0][0].t, detected[0][1], detected[0][2]))
    events, _ = syscalls(lab, binary, "nc1-strace")
    assert events != [("fsync", "commits")] + ONE_COMMIT * 2
    print("NC-1 in-place commit: syscall-order test also fails")

    nc9(lab)

    # NC-11: identity check disabled, resume with B changed.
    binary = build_nc("inject-no-g9")
    cfg = lab.config("nc11.json", batch=128)
    run = crashed("nc11", index("step.reduced", 150))
    assert lab.run(run, cfg=cfg).returncode == 2
    ok(lab.run(run, cfg=cfg, binary=binary))
    out = lab.check(run).stdout
    assert "run_id mismatch at t=151" in out and "G2 violation at (t=151, s=0)" in out, out
    diff = lab.check(run, "--golden", lab.golden).stdout.strip()
    assert diff == "DIVERGENCE t=151 field=run class=identity", diff
    print("NC-11 G9 off: normal build exit 2; injected build resumes, checker: run_id mismatch and G2 violation at t=151; %s" % diff)

    # NC-14: FTZ set; the MXCSR assert must stop the process.
    binary = build_nc("inject-ftz")
    run = prepared(lab, "nc14")
    p = lab.run(run, binary=binary)
    assert p.returncode != 0 and "MXCSR" in p.stderr, p
    assert max(commits(run)) == 3
    is_prefix(lab, run)
    message = next(line for line in p.stderr.splitlines() if "MXCSR" in line)
    ok(lab.run(run))
    lab.verify_golden(run)
    print("NC-14 FTZ: exit %d ('%s') at t=3, nothing committed past C3; normal restart reaches golden" % (p.returncode, message))
    ncm3(lab)


def diff(lab, run, golden):
    return lab.check(run, "--golden", golden).stdout.strip()


def keep_golden(lab, name, cfg=None):
    """A golden run that keeps every state object, so the checker can classify."""
    run = lab.path(name)
    ok(lab.init(run, cfg=cfg))
    ok(lab.run(run, cfg=cfg, extra=["--keep-all-objects"]))
    return run


def ncm3(lab):
    keep = ["--keep-all-objects"]
    golden = keep_golden(lab, "nc-golden")

    # NC-4 and NC-5: the reducer depends on which worker had which shard.
    for nc_id, feature, widths, want in (("NC-4", "inject-worker-mean", (3,), "semantic"),
                                         ("NC-5", "inject-worker-order", (2, 3, 4, 5), "order")):
        binary = build_nc(feature)
        found = []
        for w in widths:
            for label, b in ((nc_id, binary), ("normal", BIN)):
                run = prepared(lab, "%s-%s-%d" % (nc_id, label, w))
                ok(lab.run(run, binary=b, workers=w, extra=keep))
                out = diff(lab, run, golden)
                if label == "normal":
                    assert out.startswith("identical"), out
                elif not out.startswith("identical"):
                    found.append("W=%d '%s'" % (w, out))
                    assert "class=" + want in out, out
                shutil.rmtree(run)
        assert found
        print("%s %s: detected at %d of %d W: %s; positive build identical" % (nc_id, feature, len(found), len(widths), "; ".join(found)))

    # NC-10: a gradient per `done` message instead of per shard.
    cfg = lab.config("short.json", steps=12, warmup=2)
    short = keep_golden(lab, "nc10-golden", cfg)
    for label, feature in (("NC-10", "inject-msg-dedupe,inject-msgfuzz"), ("normal", "inject-msgfuzz")):
        run = lab.path("nc10-" + label)
        ok(lab.init(run, cfg=cfg))
        ok(lab.run(run, cfg=cfg, binary=build_nc(feature), workers=4, extra=keep))
        out = diff(lab, run, short)
        assert ("class=semantic" in out) if label == "NC-10" else out.startswith("identical"), out
        print("%s (message fuzz): %s" % ("NC-10 dedupe by message" if label == "NC-10" else "NC-10 positive", out))

    # NC-8: the data position comes from what today's workers have done.
    binary = build_nc("inject-physical-cursor")
    for label, b in (("NC-8", binary), ("normal", BIN)):
        # The NC build computes in-process, so its hit indices differ from the normal one's.
        hits = lab.count(lambda e: lab.run(prepared(lab, "nc8-count-" + label), env=e, binary=b, workers=4),
                         "nc8-hits-" + label)
        at = next(h.k for h in hits if h.name == "step.reduced" and h.t == 62)
        run = prepared(lab, "nc8-" + label)
        control(run, [("avx2", 1)] * 4, "avx2")
        killed(lab.run(run, binary=b, workers=4, extra=keep, env={"THESEUS_FP": "coordinator:%d" % at}))
        control(run, [("avx2", 1)] * 2, "avx2")
        ok(lab.run(run, binary=b, workers=4, extra=keep))
        out = diff(lab, run, golden)
        if label == "NC-8":
            checker = next(l for l in lab.check(run).stdout.splitlines() if "G2 violation" in l)
            assert "t=63 " in out and "class=data" in out, out
            print("NC-8 physical cursor, W 4->2 across a crash: %s; checker: '%s'" % (out, checker))
        else:
            assert out.startswith("identical"), out
            print("NC-8 positive (same crash and W change): %s" % out)

    nc23(lab, golden)


def replay(lab, golden, run, binary, threads=1):
    """The checker's class when it may recompute a divergent grad with `theseus trace`."""
    return lab.check(run, "--golden", golden, "--replay-bin", binary, "--golden-bin", BIN, "--data", lab.data,
                     "--replay-threads", str(threads)).stdout.strip()


NOT_RETAINED = "field=step.shards[0].grad class=unclassified (divergent tensor not retained)"


def nc23(lab, golden=None):
    keep = ["--keep-all-objects"]
    golden = golden or keep_golden(lab, "nc-golden")

    # NC-3: the grad address forgets the state; two seeds share one scratch.
    other = lab.config("seed43.json", seed=43)
    golden43 = keep_golden(lab, "nc3-golden43", other)
    for label, binary in (("NC-3", build_nc("inject-addr-t")), ("normal", BIN)):
        a, b = lab.path("nc3a-" + label), lab.path("nc3b-" + label)
        ok(lab.init(a, binary=binary))
        ok(lab.init(b, cfg=other, binary=binary))
        os.rmdir(os.path.join(b, "scratch", "tmp"))
        os.rmdir(os.path.join(b, "scratch"))
        os.symlink(os.path.join(a, "scratch"), os.path.join(b, "scratch"))
        ok(lab.run(a, binary=binary, workers=4))
        ok(lab.run(b, cfg=other, binary=binary, workers=4, extra=keep))
        out = diff(lab, b, golden43)
        if label == "NC-3":
            assert out.endswith(NOT_RETAINED), out
            print("NC-3 (t, s) address, shared scratch: %s (%d grads taken from the other run)"
                  % (out, events(b).count('"grad_reused"')))
            # The fault is in addressing: the suspect binary computes golden grads from S_t.
            out = replay(lab, golden43, b, binary)
            assert out.endswith("class=provenance (replay reproduces golden: the committed grad is not this step's computation)"), out
            print("NC-3 with replay: %s" % out)
        else:
            assert out.startswith("identical"), out
            print("NC-3 positive (address (h_t, s), same shared scratch): %s" % out)

    # NC-2: rename instead of link for commits. B has NC-6 (split-K) active and
    # pauses before committing t=1; A runs ahead; B then commits.
    for label, extra in (("link", ""), ("rename", ",inject-rename")):
        a_bin, b_bin = build_nc("inject-lock" + extra), build_nc("inject-lock,inject-splitk" + extra)
        for who, second in (("NC-6 active", b_bin), ("positive", a_bin)):
            if who == "positive" and label == "rename":
                continue
            kw = dict(binary=second, threads=4, extra=["--no-lock-unsafe", "--keep-all-objects"])
            hits = lab.count(lambda e: lab.run(prepared(lab, "nc2-count-%s-%s" % (label, who)), env=e, **kw),
                             "nc2-hits-%s-%s" % (label, who))
            at = next(h.k for h in hits if h.name == "step.reduced" and h.t == 0)
            run = prepared(lab, "nc2-%s-%s" % (label, who))
            b = lab.start(run, env={"THESEUS_FP": "coordinator:%d:stop" % at}, **kw)
            stopped(b)
            # B's grads are ephemeral files: losing them makes A compute its own.
            for d in os.listdir(os.path.join(run, "scratch")):
                if d != "tmp":
                    shutil.rmtree(os.path.join(run, "scratch", d))
            ok(lab.run(run, binary=a_bin, extra=["--no-lock-unsafe", "--keep-all-objects"]))
            send(b.pid, signal.SIGCONT)
            code = b.wait(timeout=300)
            out = diff(lab, run, golden)
            if who == "positive":
                assert code == 0 and out.startswith("identical"), (code, out)
                print("NC-2 positive (two normal coordinators, link): exit 0, %s" % out)
            elif label == "link":
                assert code == 4 and '"event":"alarm","code":4' in events(run) and out.startswith("identical"), (code, out)
                print("NC-2 with link: the stale committer exits 4 (alarm logged), store %s" % out)
            else:
                assert code == 0 and '"alarm"' not in events(run) and out.startswith("DIVERGENCE t=1 "), (code, out)
                # A value difference, not a recovery one; its delta needs the grad itself (SPEC 7.3).
                assert out.endswith(NOT_RETAINED), out
                print("NC-2 with rename: silent (exit 0, no alarm); only the offline diff sees it: %s" % out)
                out = replay(lab, golden, run, second, threads=4)
                assert "field=step.shards[0].grad class=order, suspected" in out, out
                print("NC-2 with rename, replay: %s" % out)


# --- snapshot cadence, dual execution and head repair ------------------------

def content(run):
    """{path: sha256} of everything in the run but the logs."""
    out = {}
    for d, _, files in os.walk(run):
        for f in files:
            path = os.path.join(d, f)
            if os.sep + "log" + os.sep not in path:
                with open(path, "rb") as fh:
                    out[path] = hashlib.sha256(fh.read()).hexdigest()
    return out


def object_of(run, t):
    return os.path.join(run, "objects", json.loads(commits(run)[t])["state"]["object"])


def at_head(lab, name, t, hits, **kw):
    """A run killed just after the side effects of C_t."""
    run = prepared(lab, name)
    k = next(h.k for h in hits if h.name == "step.side_effects" and h.t == t - 1)
    killed(lab.run(run, env={"THESEUS_FP": "coordinator:%d" % k}, **kw))
    assert max(commits(run)) == t
    return run


def cadence(lab):
    for k in (1, 8, 32):
        for dual in (False, True):
            lab.physical(k, dual)
            for workers in (None, 4):
                run = prepared(lab, "cad-%d-%d-%s" % (k, dual, workers))
                ok(lab.run(run, workers=workers))
                lab.verify_golden(run)
                objects = len(os.listdir(os.path.join(run, "objects")))
                shutil.rmtree(run)
            print("cadence: k=%-2d dual=%-5s in-process and 4 workers: head=golden, %d objects retained" % (k, dual, objects))
    lab.physical(8, True)
    run = prepared(lab, "cad-w1")
    ok(lab.run(run, workers=1))
    lab.verify_golden(run)
    print("cadence: k=8 dual, 1 worker (both kernels in one process): head=golden")
    lab.physical(8)
    run = prepared(lab, "cad-oracle")
    ok(lab.run(run, extra=["--keep-all-objects"]))
    p = ok(sh([sys.executable, os.path.join(ROOT, "tools/oracle_f64.py"), run, "--data", lab.data]))
    print("cadence: oracle_f64 on a k=8 run (states replayed by trace --dump-state): %s" % p.stdout.splitlines()[-1])
    lab.physical()


def cadence_crashes(lab):
    """Kills in steps with and without a snapshot, then kills during the replay recovery."""
    lab.physical(8)
    hits = lab.count(lambda e: lab.run(prepared(lab, "cc-count"), env=e), "cc-hits")
    points = [h for h in hits if h.t in (9, 15) and not h.name.startswith("rec.")]
    assert not any(h.name == "commit.state_link" for h in points if h.t == 9)
    assert any(h.name == "commit.state_link" for h in points if h.t == 15)
    _, failures = parallel([(crash_case, lab, "cc-s%d" % h.k, h.k) for h in points], JOBS)

    base = at_head(lab, "cc-base", 13, hits)
    probe = lab.copy(base, "cc-probe")
    rec = [h for h in lab.count(lambda e: lab.run(probe, env=e), "cc-rec") if h.name.startswith("rec.")]
    assert sum(h.name == "rec.replayed" for h in rec) == 5, rec  # S_8 -> S_13

    def recovery(h):
        run = lab.copy(base, "cc-r%d" % h.k)
        killed(lab.run(run, env={"THESEUS_FP": "coordinator:%d" % h.k}))
        ok(lab.run(run))
        lab.verify_golden(run)

    _, more = parallel([(recovery, h) for h in rec], JOBS)

    # With workers: the state of a step without a snapshot goes through scratch/.
    whits = lab.count(lambda e: lab.run(prepared(lab, "cc-wcount"), env=e, workers=2), "cc-whits")
    wpoints = [h for h in whits if h.t == 9 and h.name.startswith(("step.", "commit."))]
    names = {h.name for h in wpoints}
    assert "step.state_scratch" in names, names

    def with_workers(h):
        run = prepared(lab, "cc-w%d" % h.k)
        killed(lab.run(run, env={"THESEUS_FP": "coordinator:%d" % h.k}, workers=2))
        ok(lab.run(run, workers=2))
        lab.verify_golden(run)

    _, wfail = parallel([(with_workers, h) for h in wpoints], PJOBS)
    print("cadence crashes (k=8): %d in-process (steps 9 and 15), %d during replay recovery, %d with 2 workers; %d failed"
          % (len(points), len(rec), len(wpoints), len(failures + more + wfail)))
    assert not failures + more + wfail

    # A head without a snapshot is accepted only if the replay reproduces its record.
    bad = lab.copy(base, "cc-tamper")
    path = os.path.join(bad, "commits", "%010d.json" % 13)
    c = json.loads(commits(bad)[13])
    c["step"]["loss_sum"] = "0x%08x" % (int(c["step"]["loss_sum"], 16) ^ 1)
    with open(path, "wb") as f:
        f.write(json.dumps(c, separators=(",", ":")).encode())
    trusting = lab.copy(bad, "cc-tamper-nc")
    p = lab.run(bad)
    assert p.returncode == 5 and "re-execution" in p.stderr, p
    p = lab.run(trusting, binary=build_nc("inject-no-replay-check"))
    assert p.returncode == 0 and head(trusting) != lab.head, p
    print("cadence: tampered head record at k=8 -> exit 5; NC no-replay-check: exit 0 with a wrong head")

    # GC keeps the newest snapshot at or below every retained commit.
    for label, binary in (("GC", BIN), ("NC", build_nc("inject-gc-no-anchor"))):
        run = prepared(lab, "cc-gc-" + label)
        k = next(h.k for h in hits if h.name == "step.control_applied" and h.t == 20)
        killed(lab.run(run, binary=binary, env={"THESEUS_FP": "coordinator:%d" % k}))
        out = lab.check(run).stdout.strip()
        assert out.startswith("check: OK") if label == "GC" else "missing state object at t=16" in out, out
        print("cadence: %s at head 21, k=8: %s" % (label if label == "GC" else "NC gc-no-anchor", out.splitlines()[0]))
    lab.physical()


def dualexec(lab):
    golden = keep_golden(lab, "dual-golden")
    for feature, modes in (("inject-flip-grad", (None, 1, 4)), ("inject-flip-update", (None, 4))):
        binary = build_nc(feature)
        for workers in modes:
            name = "dual-%s-%s" % (feature, workers)
            lab.physical(1, True)
            run = prepared(lab, name)
            p = lab.run(run, binary=binary, workers=workers)
            assert p.returncode == 4 and max(commits(run)) == 3, (p.returncode, p.stderr, max(commits(run)))
            assert '"event":"alarm","code":4' in events(run)
            ok(lab.run(run, workers=workers))  # the alarmed grads were set aside
            lab.verify_golden(run)
            lab.physical()
            bad = prepared(lab, name + "-nc")
            p = lab.run(bad, binary=binary, workers=workers)
            out = diff(lab, bad, golden)
            assert p.returncode == 0 and out.startswith("DIVERGENCE t=4 "), (p, out)
            print("dual %-18s workers=%-4s: exit 4, head stays t=3, restart golden; without --dual-exec: exit 0, %s"
                  % (feature[7:], workers, out))

    # Lost, duplicated, late and wrong `done` messages must not stand in for an execution.
    cfg = lab.config("fuzz20.json", steps=20, warmup=2)
    short = keep_golden(lab, "dual-short", cfg)
    lab.physical(8, True)
    run = lab.path("dual-fuzz")
    ok(lab.init(run, cfg=cfg))
    ok(lab.run(run, cfg=cfg, binary=build_nc("inject-msgfuzz"), workers=4))
    out = diff(lab, run, short)
    assert out.startswith("identical"), out
    print("dual k=8 under message fuzz: %s" % out)
    lab.physical()


def repair_argv(lab, run, k=1, binary=BIN):
    return [binary, "repair", run, "--config", lab.cfg, "--data", lab.data, "--snapshot-every", str(k)]


def repair(lab):
    hits = lab.count(lambda e: lab.run(prepared(lab, "rep-count"), env=e), "rep-hits")

    for k, t, broken in ((1, 62, 62), (8, 13, 8), (8, 16, 16)):
        lab.physical(k)
        khits = hits if k == 1 else lab.count(lambda e: lab.run(prepared(lab, "rep-c%d%d" % (k, t)), env=e), "rep-h%d%d" % (k, t))
        base = at_head(lab, "rep-%d-%d" % (k, t), t, khits)
        flip(object_of(base, broken), 100)
        run = lab.copy(base, "rep-%d-%d-run" % (k, t))
        p = lab.run(run)
        assert p.returncode == 5, p
        probe = lab.copy(base, "rep-%d-%d-probe" % (k, t))
        points = lab.count(lambda e: sh(repair_argv(lab, probe, k), e), "rep-p%d%d" % (k, t))
        p = ok(sh(repair_argv(lab, run, k)))
        assert os.path.exists(object_of(run, broken) + ".corrupt"), p
        said = p.stdout.strip()
        ok(lab.run(run))
        lab.verify_golden(run)

        def crashed(h):
            d = lab.copy(base, "rep-%d-%d-%d" % (k, t, h.k))
            killed(sh(repair_argv(lab, d, k), {"THESEUS_FP": "coordinator:%d" % h.k}))
            ok(sh(repair_argv(lab, d, k)))
            ok(lab.run(d))
            lab.verify_golden(d)

        _, failures = parallel([(crashed, h) for h in points], JOBS)
        assert not failures and any(h.name == "repair.removed" for h in points)
        print("repair: k=%d head t=%d, flipped snapshot %d: run exit 5, %s, run golden; %d crash points in repair, all golden"
              % (k, t, broken, said, len(points)))
    lab.physical()

    base = at_head(lab, "rep-alone", 62, hits)
    for name in os.listdir(os.path.join(base, "objects")):
        if os.path.join(base, "objects", name) != object_of(base, 62):
            os.remove(os.path.join(base, "objects", name))
    flip(object_of(base, 62), 100)
    before = content(base)
    p = sh(repair_argv(lab, base))
    assert p.returncode == 5 and "no intact snapshot" in p.stderr and content(base) == before, p
    print("repair: no intact ancestor -> exit 5, nothing changed")

    # The replay must reproduce the recorded hash. Here the repairing binary computes wrong values.
    for label, features in (("check", "inject-flip-update"), ("NC", "inject-flip-update,inject-no-replay-check")):
        run = at_head(lab, "rep-wrong-" + label, 4, hits)
        for t in (1, 2, 3):
            os.remove(object_of(run, t))
        flip(object_of(run, 4), 100)
        before = content(run)
        p = sh(repair_argv(lab, run, binary=build_nc(features)))
        if label == "check":
            assert p.returncode == 5 and "does not equal" in p.stderr and content(run) == before, p
            print("repair: wrong replay -> exit 5, nothing changed")
        else:
            with open(object_of(run, 4), "rb") as f:
                wrong = hashlib.sha256(f.read()).hexdigest() != os.path.basename(object_of(run, 4))
            q = lab.run(run)
            assert p.returncode == 0 and wrong and q.returncode == 5, (p, q)
            print("repair NC no-replay-check: publishes wrong bytes under the recorded name; the next run exits 5")

    # A missing head object is what a skipped snapshot looks like: replay, not exit 5.
    run = at_head(lab, "rep-missing", 62, hits)
    os.remove(object_of(run, 62))
    ok(lab.run(run))
    lab.verify_golden(run)
    print("repair: deleted (not corrupt) head object at k=1: run replays S_62 from S_61 and finishes golden")


def features(lab):
    for f in (cadence, cadence_crashes, dualexec, repair):
        f(lab)
        sys.stdout.flush()


COMMANDS = {f.__name__: f for f in (golden, matrix, corrupt, g9, strace, writes, oracle, selftest, failpoints, nc,
                                    g1, dup, demo, targeted, campaign, ncm3, nc23, cost,
                                    exclusivity, paused, zombie, two, enospc, fulllog, fuzz, smoke,
                                    cadence, cadence_crashes, dualexec, repair, features, nc9)}
QUICK = ["golden", "matrix", "selftest", "oracle", "corrupt", "g9", "strace", "writes", "demo", "enospc", "fulllog"]
CI = ["selftest", "demo", "nc9"]  # the default tools/ci.sh: checker self-test, crash and control smoke


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=[*COMMANDS, "quick", "all", "ci"])
    ap.add_argument("--model", default="mlp", choices=("mlp", "gpt"))
    ap.add_argument("--runs", type=int, help="campaign size (default 300; gpt 100)")
    ap.add_argument("--seed", type=int, default=1, help="demo and campaign")
    ap.add_argument("--snapshot-every", type=int, default=1, help="of the runs under test (golden is k=1)")
    ap.add_argument("--dual-exec", action="store_true", help="of the runs under test")
    ap.add_argument("--work", default=os.path.join(ROOT, "target/chaos"), help="on ext4; never deleted as a whole")
    a = ap.parse_args()
    changes = {}
    if a.model == "gpt":
        if a.command not in ("golden", "smoke", "g1", "failpoints", "campaign"):
            ap.error("--model gpt runs golden, smoke, g1, failpoints or campaign")
        SLICE.clear()
        SLICE.update(json.load(open(os.path.join(ROOT, "tools/gpt.json"))))
        if a.command in ("smoke", "failpoints"):
            changes = {"steps": 10}  # = warmup, so lr(0) is as in the full run
        if a.command == "failpoints":
            global STEPS, JOBS, PJOBS
            STEPS, JOBS, PJOBS = (0, 1, 9), 10, 3  # a GPT run needs far more CPU than an MLP run
    elif a.command == "smoke":
        ap.error("smoke is for --model gpt")
    a.runs = a.runs or (100 if a.model == "gpt" else 300)
    lab = Lab(a.work, a.model, **changes)
    SLICE.update(changes)
    if a.snapshot_every != 1 or a.dual_exec:
        lab.physical(a.snapshot_every, a.dual_exec)
    print("work dir: %s" % lab.work)
    for name in {"quick": QUICK, "ci": CI, "all": QUICK + ["failpoints", "nc"]}.get(a.command, [a.command]):
        sys.stdout.flush()
        kw = {"campaign": dict(runs=a.runs, seed=a.seed), "demo": dict(seed=a.seed)}.get(name, {})
        COMMANDS[name](lab, **kw)
    return 0


if __name__ == "__main__":
    sys.exit(main())
