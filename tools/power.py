#!/usr/bin/env python3
"""F-power (PLAN M4, TESTING 5): enumerate crash states from a strace of real runs.

    power.py selftest|v1|nc|k8|quick|all [--work DIR]
    power.py --model gpt v1 [--snapshot-every K] [--workers N] [--work DIR]

`--model gpt` enumerates steps {0, 7} of tools/gpt.json (commit 8 is a snapshot for
K=8), then NC-13 at step 7 as the positive control. Cuts inside a run of appends to
one file are thinned (`thin`), so this is not exhaustive over cuts.

`k8` is `v1` with --snapshot-every 8 at the steps around the snapshot of commit 8,
plus NC-13 (no objects fsync) at the step that writes it.

Persistence model (POSIX-allowed, deliberately weaker than ext4 ordered mode):
- A file's data is durable only up to its last fsync. The unsynced tail may be
  kept, absent, cut in half, or present in length but read as zeros.
- A directory entry change (create, mkdir, link, unlink, rmdir) is durable only
  after an fsync of that directory. Each name independently holds its durable
  value or any later one. A rename is an independent link plus unlink.
Not modelled: reordering or holes inside one unsynced tail, torn sectors, inode
metadata (mode, times), a second power cut during recovery, ext4 specifics.

Critical choices (everything except files under tmp/ and scratch/, and the
per-commit scratch directories) are enumerated exhaustively at every cut. The
ephemeral ones are too many for a product: each cut takes all-lost, all-kept,
all-zeroed, all-halved and four seeded random assignments of them.

A negative control may leave a directory unsynced for good, which makes the
critical product astronomical. There (only) a large cut is sampled, and the
search stops at the first cut with a violation. `v1` refuses to sample.
"""

import argparse
import collections
import concurrent.futures
import functools
import hashlib
import itertools
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile

import check
from chaos import BIN, CORPUS, ROOT, SLICE, build_nc, ok, sh

DIR = "dir"
STEPS = (0, 1, 62)
RUN_STEPS = 64  # the smallest run that has step 62 and one step after it
SYSCALLS = ("open,openat,creat,write,writev,pwrite64,pwritev,pwritev2,fsync,fdatasync,sync,syncfs,link,linkat,"
            "rename,renameat,renameat2,unlink,unlinkat,mkdir,mkdirat,rmdir,symlink,symlinkat,truncate,ftruncate,"
            "fallocate,copy_file_range,sendfile")
CRITICAL_LIMIT = 1 << 14
JOBS = min(32, 2 * (os.cpu_count() or 4))
BATCH = 64 * JOBS  # crash states held in memory before recovering them


# Workers' stderr: appended by several processes at once, so a trace cannot order
# it, and nothing reads it. Left out of the model.
UNTRACKED = re.compile(r"run/log/workers-\d+\.log")


# --- trace -----------------------------------------------------------------

def unhex(s):
    return bytes.fromhex(s.replace("\\x", ""))


ARG = re.compile(r'(?:AT_FDCWD|\d+)<((?:\\x[0-9a-f]{2})*)>(?:\(deleted\))?'
                 r'|"((?:\\x[0-9a-f]{2})*)"(\.\.\.)?'
                 r'|([^,()<>"\s][^,()<>"]*)')


def parse_args(text):
    """(kind, value) per argument: fd -> its path, str -> bytes, word -> text."""
    out = []
    for m in ARG.finditer(text):
        fd, string, cut, word = m.groups()
        assert not cut, "strace cut a string short; raise -s"
        if fd is not None:
            out.append(("fd", os.fsdecode(unhex(fd))))
        elif string is not None:
            out.append(("str", unhex(string)))
        else:
            out.append(("fd", None) if word == "AT_FDCWD" else ("word", word.strip()))
    return out


def syscalls(path):
    """(name, args, result) of every successful call, in completion order."""
    pending = {}
    with open(path) as f:
        for line in f:
            pid, _, rest = line.rstrip("\n").partition(" ")
            rest = rest.lstrip()
            if rest.endswith("<unfinished ...>"):
                pending[pid] = rest[:-len("<unfinished ...>")]
                continue
            if rest.startswith("<... "):
                rest = pending.pop(pid) + rest.split("resumed>", 1)[1]
            m = re.match(r"(\w+)\((.*)\)\s+= (-?\d+|\?)", rest)
            if m and m[3] != "?" and not m[3].startswith("-"):
                yield m[1], m[2], int(m[3])


def operations(trace, root):
    """The trace as model operations on paths relative to `root`."""
    def rel(path):
        p = os.path.relpath(os.path.normpath(path), root)
        return None if p == ".." or p.startswith("../") or UNTRACKED.fullmatch(p) else p

    def at(args):
        """Consume one path: an optional dirfd and a string."""
        kind, value = args.pop(0)
        base = None
        if kind == "fd":
            base, (kind, value) = value, args.pop(0)
        name = os.fsdecode(value)
        assert os.path.isabs(name) or base, "relative path without a directory: %s" % name
        return rel(os.path.join(base or "/", name))

    ops = []
    for name, text, result in syscalls(trace):
        args = parse_args(text)
        if name in ("open", "openat", "creat"):
            path = at(args)
            flags = args[0][1] if args else "O_CREAT|O_TRUNC"
            if path is None or not re.search("O_WRONLY|O_RDWR|O_CREAT|O_TRUNC", flags):
                continue
            # The model only appends, so the run must only append.
            assert "O_TRUNC" not in flags and ("O_EXCL" in flags or "O_APPEND" in flags), (path, flags)
            ops.append(("create", path))
        elif name in ("write", "fsync", "fdatasync"):
            path = args[0][1]
            path = rel(path) if path and path.startswith("/") else None
            if path is None:
                continue
            if name == "write":
                data = args[1][1]
                assert result <= len(data)
                ops.append(("write", path, data[:result]))
            else:
                ops.append(("fsync", path))
        elif name in ("link", "linkat", "rename", "renameat", "renameat2"):
            src, dst = at(args), at(args)
            if src is None and dst is None:
                continue
            assert src is not None and dst is not None, "%s across the model root" % name
            ops.append(("link", src, dst))
            if name.startswith("rename"):
                ops.append(("unlink", src))
        elif name in ("unlink", "unlinkat", "rmdir", "mkdir", "mkdirat"):
            path = at(args)
            if path is not None:
                ops.append(("mkdir" if name.startswith("mkdir") else "unlink", path))
        else:
            paths = [v for k, v in args if k == "fd" and v and v.startswith("/") and rel(v)]
            assert name not in ("sync", "syncfs") and not paths and root not in text, "unmodelled %s" % name
    return ops


class Capture:
    """The operations of commands run one after another in `base`, with no power cut between them."""

    def __init__(self, base):
        self.base = os.path.realpath(base)
        self.ops = []

    def run(self, argv, env=None, expect=0):
        trace = os.path.join(os.path.dirname(self.base), "trace")
        p = sh(["strace", "-f", "-y", "-xx", "-s", str(1 << 26), "-o", trace, "-e", "trace=" + SYSCALLS, *argv], env)
        assert p.returncode == expect, "exit %d: %s\n%s" % (p.returncode, " ".join(argv), p.stderr)
        self.ops += operations(trace, self.base)
        os.remove(trace)
        return p.stdout

    def verify(self):
        """The parser saw every mutation: replaying it reproduces the real directory."""
        model = Model()
        for op in self.ops:
            model.apply(op)
        real = {}
        for d, dirs, files in os.walk(self.base):
            for n in dirs:
                real[os.path.relpath(os.path.join(d, n), self.base)] = DIR
            for n in files:
                path = os.path.join(d, n)
                name = os.path.relpath(path, self.base)
                if not UNTRACKED.fullmatch(name):
                    real[name] = check.read(path)
        replayed = {p: DIR if v == DIR else bytes(v.data) for p, v in model.now.items() if v is not None}
        assert replayed == real, "replayed tree differs from disk at %s" % sorted(
            p for p in set(real) | set(replayed) if real.get(p) != replayed.get(p))[:5]


# --- model -----------------------------------------------------------------

class Inode:
    def __init__(self):
        self.data = bytearray()
        self.synced = 0
        self.cached = None, None

    def variants(self):
        """Contents this file may have after a power cut; durable first, current last."""
        key = (len(self.data), self.synced)  # data is append-only
        if key != self.cached[0]:
            self.cached = key, self._variants()
        return self.cached[1]

    def _variants(self):
        keep, data = self.synced, bytes(self.data)
        if keep == len(data):
            return [data]
        tail = len(data) - keep
        return list(dict.fromkeys([data[:keep], data[:keep] + bytes(tail), data[:keep + tail // 2], data]))


class Model:
    def __init__(self):
        self.now = {}      # name -> Inode | DIR | None
        self.pending = {}  # name -> [durable value, later values...]
        self.observed = -1  # highest commit a reader reported

    def set(self, path, value):
        self.pending.setdefault(path, [self.now.get(path)]).append(value)
        self.now[path] = value

    def apply(self, op):
        kind, path = op[0], op[1]
        if kind == "observe":
            self.observed = max(self.observed, path)
        elif kind == "mkdir":
            self.set(path, DIR)
        elif kind == "create":
            if self.now.get(path) is None:
                self.set(path, Inode())
        elif kind == "write":
            self.now[path].data += op[2]
        elif kind == "link":
            self.set(op[2], self.now[path])
        elif kind == "unlink":
            self.set(path, None)
        elif path == "." or self.now.get(path) == DIR:  # fsync of a directory
            for name in [n for n in self.pending if (os.path.dirname(n) or ".") == path]:
                del self.pending[name]
        else:
            inode = self.now[path]
            inode.synced = len(inode.data)


def ephemeral(path):
    parts = path.split("/")[1:]  # drop the run directory
    return len(parts) > 1 and parts[0] in ("tmp", "scratch") and parts != ["scratch", "tmp"]


def sample(dims, rng):
    """For a product too large to walk: all-lost, all-kept, each one alone lost, and random ones."""
    lost, kept = [v[0] for _, v in dims], [v[-1] for _, v in dims]
    yield lost
    yield kept
    for i in range(len(dims)):
        yield kept[:i] + [lost[i]] + kept[i + 1:]
    for _ in range(64):
        yield [rng.choice(v) for _, v in dims]


def states(model, seed, sampling=False):
    """Every tree {path: bytes | DIR} the model allows now (see the module docstring)."""
    names, fixed = {}, {}
    for path, value in model.now.items():
        values = list(dict.fromkeys(model.pending.get(path, [value])))
        if len(values) > 1:
            names[path] = values
        elif values[0] is not None:
            fixed[path] = values[0]
    reach = collections.defaultdict(list)  # inode -> names it may have
    for path, values in itertools.chain(names.items(), ((p, [v]) for p, v in fixed.items())):
        for v in values:
            if isinstance(v, Inode):
                reach[v].append(path)
    files = {i: i.variants() for i in reach}

    critical, other = [], []
    for path, values in names.items():
        (other if ephemeral(path) else critical).append((path, values))
    for inode, variants in files.items():
        if len(variants) > 1:
            (other if all(map(ephemeral, reach[inode])) else critical).append((inode, variants))

    size = 1
    for _, values in critical:
        size *= len(values)
    assert sampling or size <= CRITICAL_LIMIT, "%d critical states at one cut" % size

    rng = random.Random(seed)
    extra = [[v[0] for _, v in other], [v[-1] for _, v in other]]
    # Zeroed and halved tails of the ephemeral files, their names kept.
    extra += [[v[min(i, len(v) - 1)] if isinstance(k, Inode) else v[-1] for k, v in other] for i in (1, 2)]
    extra += [[rng.choice(v) for _, v in other] for _ in range(4)]

    order = sorted(fixed.keys() | names.keys())  # parents sort before children
    product = itertools.product(*(v for _, v in critical))
    for chosen in product if size <= CRITICAL_LIMIT else sample(critical, rng):
        for rest in extra if other else [[]]:
            pick = dict(zip((k for k, _ in critical), chosen))
            pick.update(zip((k for k, _ in other), rest))
            tree = {}
            for path in order:
                value = pick[path] if path in names else fixed[path]
                parent = os.path.dirname(path)
                if value is None or (parent and tree.get(parent) != DIR):
                    continue
                if value != DIR:
                    value = pick[value] if value in pick else files[value][-1]
                tree[path] = value
            yield tree


@functools.lru_cache(maxsize=256)
def content_sha(data):
    return hashlib.sha256(data).digest()


def digest(tree, skip=None):
    h = hashlib.sha256()
    for path, value in sorted(tree.items()):
        if not (skip and path.startswith(skip)):
            data = b"d" if value == DIR else b"f" + content_sha(value)
            h.update(b"%s\0%d\0" % (path.encode(), len(data)) + data)
    return h.digest()


# --- oracle ----------------------------------------------------------------

def inspect(tree, golden, observed):
    """Violations visible in the crash state itself, before recovery."""
    errs = []
    commits = {int(p[len("run/commits/"):-5]): v for p, v in tree.items()
               if re.fullmatch(r"run/commits/[0-9]{10}\.json", p)}
    head = len(commits) - 1
    if sorted(commits) != list(range(len(commits))):
        errs.append("gap in commits: %s" % sorted(commits))
    bad = [t for t, b in sorted(commits.items()) if b != golden["commits"].get(t)]
    if bad:
        errs.append("commit %d is visible and is not golden (%d bytes)" % (bad[0], len(commits[bad[0]])))
    elif commits:
        if tree.get("run/genesis.json") != golden["genesis"]:
            errs.append("commit %d is visible without a good genesis.json" % head)
        k = golden["k"]
        anchor = head if head == RUN_STEPS else head - head % k  # the newest snapshot at or below the head
        obj = json.loads(commits[anchor])["state"]["object"]
        data = tree.get("run/objects/" + obj)
        if data is None or hashlib.sha256(data).hexdigest() != obj:
            errs.append("committed state object of t=%d is %s" % (anchor, "missing" if data is None else "corrupt"))
    log = tree.get("run/log/events.jsonl", b"")
    said = [int(t) for t in re.findall(rb'\{"event":"committed","t":(\d+),"commit":"[0-9a-f]{64}"\}\n', log)]
    if said and max(said) > head:
        errs.append("side-effect log names t=%d, head is %d" % (max(said), head))
    if observed > head:
        errs.append("a reader saw t=%d, head is %d" % (observed, head))
    return errs


def recover(job):
    """Materializes one crash state, restarts the run and checks the result."""
    tree, golden, binary = job
    with tempfile.TemporaryDirectory(dir=golden["shm"]) as work:
        for path, value in sorted(tree.items()):
            full = os.path.join(work, path)
            if value == DIR:
                os.mkdir(full, 0o700)
            else:
                with open(full, "wb") as f:
                    f.write(value)
        run = os.path.join(work, "run")
        common = [run, "--config", golden["cfg"], "--data", golden["data"]]
        cadence = ["--snapshot-every", str(golden["k"])]
        if "run/commits/0000000000.json" not in tree:
            p = sh([binary, "init", *common])
            if p.returncode:
                return "init after the crash: exit %d: %s" % (p.returncode, p.stderr.strip()[-300:])
        p = sh([binary, "run", *common, "--inprocess", *cadence])
        if p.returncode:
            return "recovery: exit %d: %s" % (p.returncode, p.stderr.strip()[-300:].replace(work, "<run>"))
        for t, want in golden["commits"].items():
            path = os.path.join(run, "commits", "%010d.json" % t)
            if not os.path.exists(path) or check.read(path) != want:
                return "recovered commit %d is not golden" % t
        errs = check.check(run, golden["data"], golden["k"])
        return "check.py: " + errs[0] if errs else None


Result = collections.namedtuple("Result", "cuts states distinct recoveries violations")


class Lab:
    def __init__(self, work, pool, k=1):
        os.makedirs(work, exist_ok=True)
        self.work = tempfile.mkdtemp(dir=work)
        self.pool = pool
        gpt = SLICE["model"]["kind"] == "gpt"
        self.data = CORPUS if gpt else os.path.join(self.work, "data.bin")
        self.cfg = os.path.join(self.work, "cfg.json")
        if not gpt:
            ok(sh([BIN, "gen-data", self.data, "--records", "4000", "--seed", "7"]))
        with open(self.cfg, "w") as f:
            json.dump(dict(SLICE, steps=RUN_STEPS), f)
        self.shm = tempfile.mkdtemp(prefix="theseus-power-", dir="/dev/shm")
        golden = os.path.join(self.shm, "golden")
        ok(sh([BIN, "init", golden, "--config", self.cfg, "--data", self.data]))
        ok(sh([BIN, "run", golden, "--config", self.cfg, "--data", self.data, "--inprocess", "--kernel", "scalar"]))
        self.golden = {
            "genesis": check.read(os.path.join(golden, "genesis.json")),
            "commits": {t: check.read(os.path.join(golden, "commits", "%010d.json" % t)) for t in range(RUN_STEPS + 1)},
            "cfg": self.cfg, "data": self.data, "shm": self.shm, "k": k,
        }
        shutil.rmtree(golden)

    def close(self):
        shutil.rmtree(self.shm)

    def capture(self, name):
        base = os.path.join(self.work, name, "base")
        os.makedirs(base)
        return Capture(base)

    def argv(self, command, cap, binary=BIN, *extra):
        argv = [binary, command, os.path.join(cap.base, "run")]
        return argv if command == "status" else argv + ["--config", self.cfg, "--data", self.data, *extra]

    def full_run(self, name, binary=BIN, workers=None):
        cap = self.capture(name)
        mode = ["--inprocess"] if workers is None else ["--workers", str(workers)]
        mode += ["--snapshot-every", str(self.golden["k"])]
        cap.run(self.argv("init", cap, binary))
        cap.run(self.argv("run", cap, binary, *mode))
        cap.verify()
        return cap

    def enumerate(self, ops, cuts, binary=BIN, detect=False):
        """Checks every state at every cut; `cuts` are numbers of operations applied.
        `detect` is for negative controls: see the module docstring."""
        model, seen, recovered, jobs, bad = Model(), set(), set(), [], []
        total, done = 0, 0

        def drain():
            errs = self.pool.map(recover, [job for _, job in jobs], chunksize=4)
            bad.extend((*at, err) for (at, _), err in zip(jobs, errs) if err)
            jobs.clear()

        for i in range(len(ops) + 1):
            if i:
                model.apply(ops[i - 1])
            if i not in cuts:
                continue
            at = (i, " ".join(map(str, ops[i - 1][:1] + ops[i - 1][1:3 if ops[i - 1][0] == "link" else 2])))
            done += 1
            for tree in states(model, i, detect):
                total += 1
                key = (digest(tree), model.observed)
                if key in seen:
                    continue
                seen.add(key)
                errs = inspect(tree, self.golden, model.observed)
                if errs:
                    bad.append((*at, errs[0]))
                # Recovery reads nothing under log/, so states differing only there share one.
                rkey = digest(tree, skip="run/log/")
                if rkey not in recovered:
                    recovered.add(rkey)
                    jobs.append((at, (tree, self.golden, binary)))
                if len(jobs) >= BATCH:
                    drain()
            if detect and bad:
                break
        drain()
        return Result(done, total, len(seen), len(recovered), bad)


def window(ops, step):
    """Cuts of step `step`: from the durable C_step to the first file created after C_{step+1} is durable."""
    durable, linked = {}, None
    for i, op in enumerate(ops):
        m = op[0] == "link" and re.fullmatch(r"run/commits/(\d{10})\.json", op[2])
        if m:
            linked = int(m[1])
        elif op[:2] == ("fsync", "run/commits") and linked is not None:
            durable.setdefault(linked, i + 1)
    start = durable[step] if step else 0
    # A protocol that never fsyncs commits/ has no window; let it fail loudly.
    end = next((i for i in range(durable[step + 1], len(ops)) if ops[i][0] == "create"), len(ops))
    return set(range(start, end + 1))


def thin(ops, cuts):
    """Drops cuts inside a run of appends to one file, keeping the first, middle and last
    write of each run. The GPT writes a file once per tensor. NOT exhaustive."""
    keep, i = set(), 0
    while i <= len(ops):
        j = i
        if i and ops[i - 1][0] == "write":
            while j < len(ops) and ops[j][:2] == ops[i - 1][:2]:
                j += 1
        keep |= {i, (i + j) // 2, j}
        i = j + 1
    return cuts & keep


def report(label, r):
    print("%s: %d cuts, %d crash states (%d distinct), %d recoveries, %d violations"
          % (label, r.cuts, r.states, r.distinct, r.recoveries, len(r.violations)))
    kinds = collections.defaultdict(list)
    for v in r.violations:
        kinds[re.sub(r"[0-9a-f]{8,}|\d+", "N", v[2])[:160]].append(v)
    for found in sorted(kinds.values(), key=len, reverse=True)[:4]:
        print("  %dx, first at cut %d after `%s`: %s" % (len(found), *found[0]))
    sys.stdout.flush()


# --- commands --------------------------------------------------------------

PROBE = """
import os, sys
d = sys.argv[1]
fd = os.open(d + "/tmp", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
os.write(fd, b"synced")
os.fsync(fd)
dirfd = os.open(d, os.O_RDONLY)
os.fsync(dirfd)
os.link(d + "/tmp", d + "/name")
if sys.argv[2] == "1":
    os.fsync(dirfd)
os.write(os.open(d + "/log", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), b"abcd")
"""


def selftest(lab):
    """The tool can lose an unsynced link, and cannot lose a synced one."""
    for synced in (False, True):
        cap = lab.capture("probe%d" % synced)
        cap.run([sys.executable, "-I", "-c", PROBE, cap.base, str(int(synced))])
        cap.verify()
        model = Model()
        for op in cap.ops:
            model.apply(op)
        trees = list(states(model, 0))
        present = {t.get("name") for t in trees}
        assert present == ({b"synced"} if synced else {b"synced", None}), present
        assert {t.get("log") for t in trees} == {None, b"", bytes(4), b"ab", b"abcd"}
        print("selftest: link %s a directory fsync: %d states, the link %s; unsynced data lost, zeroed or cut"
              % ("with" if synced else "without", len(trees), "never vanishes" if synced else "can vanish"))


def v1(lab, steps=STEPS, workers=(None,)):
    for w in workers:
        cap = lab.full_run("v1-%s" % (w or "inprocess"), BIN, w)
        label = "in-process" if w is None else "%d workers" % w
        violations = 0
        for s in steps:
            r = lab.enumerate(cap.ops, window(cap.ops, s))
            report("v1 %s step %d" % (label, s), r)
            violations += len(r.violations)
        assert not violations, "v1 lost or corrupted a commit under power loss"


def reader(lab, binary, step, name):
    """The coordinator dies right after linking C_{step+1}; `status` reads; then the power goes."""
    cap, probe = lab.capture(name), lab.capture(name + "-count")
    log = os.path.join(os.path.dirname(cap.base), "hits")
    for command, extra in (("init", ()), ("run", ("--inprocess",))):
        ok(sh(lab.argv(command, probe, binary, *extra), {"THESEUS_FP_COUNT": "1", "THESEUS_FP_LOG": log}))
    with open(log) as f:
        hits = [line.split() for line in f]
    k = next(k for k, n, t, _ in hits if n == "commit.link" and int(t) == step)
    cap.run(lab.argv("init", cap, binary))
    cap.run(lab.argv("run", cap, binary, "--inprocess"), {"THESEUS_FP": "coordinator:%s" % k}, expect=-9)
    seen = int(re.search(r"head t=(\d+)", cap.run(lab.argv("status", cap, binary)))[1])
    assert seen == step + 1, (seen, step)
    cap.verify()
    cap.ops.append(("observe", seen))
    return lab.enumerate(cap.ops, {len(cap.ops)}, binary)


NCS = [("NC-12", "inject-early-side-effect"), ("NC-13", "inject-no-objects-fsync"),
       ("NC-13", "inject-no-manifest-fsync"), ("NC-16", "inject-reader-no-fsync")]


def nc(lab, steps=STEPS):
    # Positive control of NC-16; the control of NC-12 and NC-13 is `v1`, the same procedure.
    for s in steps:
        r = reader(lab, BIN, s, "reader-%d" % s)
        report("control NC-16 step %d" % s, r)
        assert not r.violations
    missed = []
    for label, feature in NCS:
        binary = build_nc(feature)
        if feature == "inject-reader-no-fsync":
            results = [(s, reader(lab, binary, s, "%s-%d" % (feature, s))) for s in steps]
        else:
            cap = lab.full_run(feature, binary)
            results = [(s, lab.enumerate(cap.ops, window(cap.ops, s), binary, detect=True)) for s in steps]
        for s, r in results:
            report("%s (%s) step %d, up to the first detection" % (label, feature, s), r)
            if not r.violations:
                missed.append((label, feature, s))
    assert not missed, "not detected: %s" % missed
    print("nc: NC-12, NC-13 (both fsyncs) and NC-16 detected at every step")


def gpt(work, pool, k, workers):
    """Step s runs s + 2 steps, so a recovery retrains no more than it must. The config
    check needs warmup <= steps, so warmup shrinks with it and lr(t) is not that of
    tools/gpt.json. The bytes written and their order are what is under test."""
    global RUN_STEPS
    violations = []
    for s in (0, 7):
        RUN_STEPS = s + 2
        SLICE["opt"] = dict(SLICE["opt"], warmup=RUN_STEPS)
        lab = Lab(work, pool, k)
        try:
            cap = lab.full_run("gpt-v1", BIN, workers)
            cuts = window(cap.ops, s)
            chosen = thin(cap.ops, cuts)
            print("gpt k=%d step %d: %d of %d cuts selected" % (k, s, len(chosen), len(cuts)), flush=True)
            r = lab.enumerate(cap.ops, chosen)
            report("v1 %s k=%d step %d" % (workers or "in-process", k, s), r)
            violations += r.violations
            if s == 7:  # positive control: the tool must see a missing fsync on this model too
                binary = build_nc("inject-no-objects-fsync")
                cap = lab.full_run("gpt-nc13", binary)
                r = lab.enumerate(cap.ops, thin(cap.ops, window(cap.ops, s)), binary, detect=True)
                report("GPT k=%d NC-13 (no objects fsync) step %d, up to the first detection" % (k, s), r)
                assert r.violations, "not detected"
        finally:
            lab.close()
    assert not violations, "v1 lost or corrupted a commit under power loss"


def k8(lab):
    v1(lab, steps=(6, 7, 8), workers=(None, 4))
    binary = build_nc("inject-no-objects-fsync")
    cap = lab.full_run("k8-nc13", binary)
    r = lab.enumerate(cap.ops, window(cap.ops, 7), binary, detect=True)
    report("k=8 NC-13 (no objects fsync) step 7, up to the first detection", r)
    assert r.violations, "not detected"


def main():
    global BATCH, JOBS
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("selftest", "v1", "nc", "k8", "quick", "all"))
    ap.add_argument("--work", default=os.path.join(ROOT, "target/power"), help="traced runs; kept")
    ap.add_argument("--model", default="mlp", choices=("mlp", "gpt"))
    ap.add_argument("--snapshot-every", type=int, default=1, help="of --model gpt")
    ap.add_argument("--workers", type=int, help="of --model gpt; default in-process")
    a = ap.parse_args()
    k = 8 if a.command == "k8" else 1
    if a.model == "gpt":
        if a.command != "v1":
            ap.error("--model gpt runs v1")
        SLICE.clear()
        SLICE.update(json.load(open(os.path.join(ROOT, "tools/gpt.json"))))
        # Each state is tens of MB and each recovery retrains the GPT.
        JOBS, BATCH = 10, 40
    with concurrent.futures.ProcessPoolExecutor(JOBS) as pool:
        if a.model == "gpt":
            gpt(a.work, pool, a.snapshot_every, a.workers)
            return 0
        lab = Lab(a.work, pool, k)
        print("work dir: %s" % lab.work)
        try:
            if a.command in ("selftest", "quick", "all"):
                selftest(lab)
            if a.command == "k8":
                k8(lab)
            if a.command == "quick":
                v1(lab, steps=(0, 1))
                cadence = Lab(a.work, pool, 8)  # commit 8 writes a snapshot; `k8` is the full set
                try:
                    v1(cadence, steps=(7,))
                finally:
                    cadence.close()
            if a.command in ("v1", "all"):
                v1(lab, workers=(None, 4))
            if a.command in ("nc", "all"):
                nc(lab)
        finally:
            lab.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
