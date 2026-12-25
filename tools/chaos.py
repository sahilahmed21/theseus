#!/usr/bin/env python3
"""Fault and conformance harness (TESTING 3, 4 and 6). M3 extends it.

    chaos.py [--work DIR] golden|matrix|corrupt|g9|strace|oracle|selftest|failpoints|nc|quick|all

`quick` is everything except `failpoints` and `nc`. The binary under test is
target/release/theseus; build it first.
"""
import argparse
import collections
import concurrent.futures as cf
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "target/release/theseus")
CHECK = os.path.join(ROOT, "tools/check.py")
SLICE = json.load(open(os.path.join(ROOT, "tools/slice.json")))
STEPS = (0, 1, 62, 63, SLICE["steps"] - 1)
JOBS = 32  # runs are fsync-bound; the journal batches concurrent fsyncs

# FAILURE_MODEL section 2: init, recovery and step roles, plus the three worker
# points that in-process shard compute also passes through.
CATALOGUE = """init.s0_written init.s0_fsync init.s0_link init.objects_fsync init.genesis_written
init.genesis_fsync init.genesis_link init.c0_written init.c0_fsync init.c0_link init.commits_fsync
rec.locked rec.commits_fsynced rec.validated rec.tmp_cleaned rec.scratch_gc rec.objects_gc rec.side_effects
step.dispatched step.grads_read step.reduced commit.state_written commit.state_fsync commit.state_link
commit.objects_fsync commit.manifest_written commit.manifest_fsync commit.link commit.tmp_unlink
commit.commits_fsync step.side_effects step.scratch_gc step.control_applied
w.shard_computed w.grad_written w.grad_link""".split()

Hit = collections.namedtuple("Hit", "k name t")


class Lab:
    """One work directory with a dataset and a golden run."""

    def __init__(self, work):
        os.makedirs(work, exist_ok=True)
        self.work = tempfile.mkdtemp(dir=work)
        self.data = self.gen_data("data.bin", 7)
        self.cfg = self.config("slice.json")
        self.golden = self.path("golden")
        ok(self.init(self.golden))
        ok(self.run(self.golden, kernel="scalar", threads=1))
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

    def run(self, run, cfg=None, data=None, binary=BIN, env=None, kernel="avx2", threads=1, extra=()):
        return sh([binary, "run", run, "--config", cfg or self.cfg, "--data", data or self.data, "--inprocess",
                   "--kernel", kernel, "--threads", str(threads), *extra], env)

    def copy(self, run, name):
        dst = self.path(name)
        shutil.copytree(run, dst)
        return dst

    def check(self, run, *args):
        return sh([sys.executable, CHECK, run, "--data", self.data, *args])

    def count(self, command, name):
        """Failpoint hits of `command(env)`, in order."""
        log = self.path(name)
        ok(command({"THESEUS_FP_COUNT": "1", "THESEUS_FP_LOG": log}))
        with open(log) as f:
            return [Hit(int(k), n, int(t)) for k, n, t in (line.split() for line in f)]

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
        ok(lab.run(run, kernel="scalar", threads=1))
        heads.append(head(run))
    assert len(set(heads)) == 1, heads

    def loss(t):
        step = json.loads(lab.commits[t])["step"]
        return float.fromhex(to_hex(step["loss_sum"])) / step["tokens"]

    first, last = loss(1), loss(SLICE["steps"])
    assert last <= 0.5 * first, (first, last)
    print("golden: 3/3 heads equal %s" % lab.head)
    print("learning: mean loss t=0 %.4f -> t=299 %.4f (ratio %.3f, need <= 0.5)" % (first, last, last / first))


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


def oracle(lab):
    run = prepared(lab, "oracle")
    ok(lab.run(run, extra=["--keep-all-objects"]))
    lab.verify_golden(run)
    print(ok(sh([sys.executable, os.path.join(ROOT, "tools/oracle_f64.py"), run, "--data", lab.data])).stdout, end="")


def selftest(lab):
    print(ok(lab.check(lab.golden, "--selftest")).stdout, end="")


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
    rec = [h for h in hits if h.name.startswith("rec.")]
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

    hit, failures, done = set(), [], collections.Counter()
    with cf.ThreadPoolExecutor(JOBS) as pool:
        jobs = {}
        for h in init_hits:
            jobs[pool.submit(init_case, lab, h.k)] = ("init", h.name, h)
        for h in fresh + step:
            jobs[pool.submit(crash_case, lab, "s-%d" % h.k, h.k)] = ("fresh-recovery" if h in fresh else "step", h.name, h)
        for i, h in enumerate(before):
            jobs[pool.submit(recovery_cases, lab, i, h)] = ("recovery-after-crash", None, h)
        for job in cf.as_completed(jobs):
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
    print("coverage: %d/%d catalogue names killed at; missing: %s" % (len(CATALOGUE) - len(missing), len(CATALOGUE), missing or "none"))
    print("not reachable without workers (M3): w.hello w.state_loaded w.done_sent")
    assert not failures and not missing


def build_nc(feature):
    target = os.path.join(ROOT, "target/nc", feature)
    ok(subprocess.run(["cargo", "build", "--release", "-p", "theseus", "--features", feature, "--target-dir", target],
                      cwd=ROOT, capture_output=True, text=True))
    return os.path.join(target, "release/theseus")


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

    # NC-9: beta powers reset on recovery.
    binary = build_nc("inject-beta-reset")
    for label, restart in (("NC-9", binary), ("normal", BIN)):
        run = crashed("nc9-" + label, index("step.reduced", 62))
        ok(lab.run(run, binary=restart))
        out = lab.check(run, "--golden", lab.golden).stdout.strip()
        if label == "NC-9":
            assert out == "DIVERGENCE t=63 field=opt class=commit/recovery", out
            print("NC-9 beta reset: %s; checker: '%s'" % (out, lab.check(run).stdout.splitlines()[0]))
        else:
            assert out.startswith("identical"), out
            print("NC-9 positive (normal build, same crash): %s" % out)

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


COMMANDS = {f.__name__: f for f in (golden, matrix, corrupt, g9, strace, oracle, selftest, failpoints, nc)}
QUICK = ["golden", "matrix", "selftest", "oracle", "corrupt", "g9", "strace"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=[*COMMANDS, "quick", "all"])
    ap.add_argument("--work", default=os.path.join(ROOT, "target/chaos"), help="on ext4; never deleted as a whole")
    a = ap.parse_args()
    lab = Lab(a.work)
    print("work dir: %s" % lab.work)
    for name in {"quick": QUICK, "all": QUICK + ["failpoints", "nc"]}.get(a.command, [a.command]):
        sys.stdout.flush()
        COMMANDS[name](lab)
    return 0


if __name__ == "__main__":
    sys.exit(main())
