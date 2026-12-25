"""F3: what is a committed training step, on a real POSIX filesystem, under real kill -9?

Commit definition under test (v0):
  1. every state object is written tmp -> fsync -> rename to objects/<sha256>, dir fsync
  2. the manifest {t, parent, objects, cursor} is written to a tmp file and fsynced
  3. COMMIT POINT: os.link(tmp, commits/<t>.json) - first writer wins (EEXIST otherwise)
  4. fsync(commits/)
  A step is committed iff commits/<t>.json exists; recovery = highest t whose
  manifest and objects validate. Nothing about step t is visible before (3).

H1  os.link gives exactly one winner when 8 processes race to commit the same t;
    os.replace (rename) does not (every racer "succeeds", last one silently wins).
H2  Under random kill -9 of the writer, the v0 protocol never exposes a torn or
    partial step (0 checker violations), and the chain t -> t+1 has no gaps/duplicates.
H3  Negative control: writing objects and the commit record in place is detected
    by the same checker (violations > 0).

H4  Enumerated crash points (os._exit at every syscall boundary of one step): v0 never
    exposes a partial step and always recovers; the in-place variant exposes one.

Scope: process crash only (page cache survives). Power loss needs LazyFS; not tested.
Run: python3 -I research/experiments/f3_commit_primitive.py <empty-scratch-dir>
"""
import hashlib
import json
import multiprocessing as mp
import os
import random
import shutil
import signal
import subprocess
import sys
import time

OBJ_BYTES = 1 << 20  # 1 MiB "state" per step
VERIFIED = set()  # checker memo: objects already hash-verified (immutable once verified in v0)


def fsync_dir(d):
    fd = os.open(d, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def state_bytes(t):
    return hashlib.sha256(str(t).encode()).digest() * (OBJ_BYTES // 32)


ACTIONS = 0


def ap():
    """Action point: with CRASH_AT=k the process dies (like kill -9) at the k-th syscall boundary."""
    global ACTIONS
    ACTIONS += 1
    if ACTIONS == int(os.environ.get("CRASH_AT", "0")):
        os._exit(137)


def write_chunks(f, data, chunk=1 << 16):
    for i in range(0, len(data), chunk):
        f.write(data[i:i + chunk])  # unbuffered file: each call is one write(2)
        ap()


def write_durable(path, data):
    with open(path, "wb", buffering=0) as f:
        ap()
        write_chunks(f, data)
        os.fsync(f.fileno())
        ap()


def writer(root, safe, steps):
    """Child process: commit steps from the recovered head onward, forever."""
    objs, commits = os.path.join(root, "objects"), os.path.join(root, "commits")
    head = recover(root)[0]
    t = 0 if head is None else head["t"] + 1
    parent = None if head is None else head["sha"]
    while t < steps:
        data = state_bytes(t)
        sha = hashlib.sha256(data).hexdigest()
        manifest = json.dumps({"t": t, "parent": parent, "objects": [sha], "cursor": t * 64}).encode()
        if safe:
            tmp = os.path.join(objs, f".tmp-{os.getpid()}")
            write_durable(tmp, data)
            os.replace(tmp, os.path.join(objs, sha)); ap()
            fsync_dir(objs); ap()
            mtmp = os.path.join(commits, f".tmp-{os.getpid()}")
            write_durable(mtmp, manifest)
            try:
                os.link(mtmp, os.path.join(commits, f"{t:08d}.json")); ap()  # commit point
            except FileExistsError:
                pass  # an earlier incarnation already committed identical t
            os.unlink(mtmp); ap()
            fsync_dir(commits); ap()
        else:  # HF-style: the step's record becomes visible first, contents are written into it in place
            with open(os.path.join(commits, f"{t:08d}.json"), "wb", buffering=0) as f:
                ap()
                write_chunks(f, manifest, chunk=len(manifest) // 2 + 1)
            with open(os.path.join(objs, sha), "wb", buffering=0) as f:
                ap()
                write_chunks(f, data)
        parent = hashlib.sha256(manifest).hexdigest()
        t += 1


def recover(root):
    """Return (head manifest or None, list of violations). Independent checker."""
    objs, commits = os.path.join(root, "objects"), os.path.join(root, "commits")
    names = sorted(n for n in os.listdir(commits) if n.endswith(".json"))
    viol, head, prev_sha = [], None, None
    for i, n in enumerate(names):
        raw = open(os.path.join(commits, n), "rb").read()
        try:
            m = json.loads(raw)
        except ValueError:
            viol.append(f"{n}: torn manifest ({len(raw)} B)")
            break
        if m["t"] != i:
            viol.append(f"{n}: gap or duplicate (t={m['t']}, position {i})")
        if m["parent"] != prev_sha:
            viol.append(f"{n}: parent chain broken")
        for o in m["objects"]:
            p = os.path.join(objs, o)
            if o in VERIFIED:
                continue
            if os.path.exists(p) and hashlib.sha256(open(p, "rb").read()).hexdigest() == o:
                VERIFIED.add(o)
            else:
                viol.append(f"{n}: object {o[:8]} missing or torn")
        if m["cursor"] != m["t"] * 64:
            viol.append(f"{n}: data cursor wrong")
        prev_sha = hashlib.sha256(raw).hexdigest()
        m["sha"] = prev_sha
        head = m
    return head, viol


def race_once(d, t, use_link, q):
    tmp = os.path.join(d, f".tmp-{os.getpid()}")
    with open(tmp, "w") as f:
        f.write(str(os.getpid()))
    target = os.path.join(d, f"{t:08d}")
    try:
        if use_link:
            os.link(tmp, target)
        else:
            os.replace(tmp, target)
        q.put(1)
    except FileExistsError:
        q.put(0)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def h1(base):
    for use_link in (True, False):
        d = os.path.join(base, "race_link" if use_link else "race_rename")
        os.makedirs(d)
        multi = 0
        rounds = 200
        for t in range(rounds):
            q = mp.Queue()
            ps = [mp.Process(target=race_once, args=(d, t, use_link, q)) for _ in range(8)]
            [p.start() for p in ps]
            [p.join() for p in ps]
            wins = sum(q.get() for _ in ps)
            multi += wins != 1
        print(f"H1 {'os.link   ' if use_link else 'os.replace'}: rounds with != 1 winner: {multi}/{rounds}")


def h2(base, safe, kills=150, steps=100000):
    root = os.path.join(base, "safe" if safe else "inplace")
    os.makedirs(os.path.join(root, "objects"))
    os.makedirs(os.path.join(root, "commits"))
    code = f"import sys; sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r}); import f3_commit_primitive as f; f.writer({root!r}, {safe}, {steps})"
    rnd = random.Random(1)
    bad_runs, first, advanced = 0, None, 0
    for _ in range(kills):
        p = subprocess.Popen([sys.executable, "-I", "-c", code])
        before = (recover(root)[0] or {"t": -1})["t"]
        time.sleep(rnd.uniform(0.05, 0.4))
        p.send_signal(signal.SIGKILL)
        p.wait()
        head, viol = recover(root)
        advanced += (head or {"t": -1})["t"] > before
        if viol:
            bad_runs += 1
            first = first or viol[0]
            VERIFIED.clear()
            if not safe:  # repair so the in-place run keeps going: drop everything from the bad commit on
                bad_t = int(viol[0][:8])
                for n in os.listdir(os.path.join(root, "commits")):
                    if n.endswith(".json") and int(n[:8]) >= bad_t:
                        os.unlink(os.path.join(root, "commits", n))
    print(f"H2/H3 {'v0 protocol' if safe else 'in-place   '}: {kills} kill -9 -> checks with violations: {bad_runs}; "
          f"kills after which the head advanced: {advanced}; final head t={head['t'] if head else None}; first violation: {first}")


def h4(base, safe):
    """Enumerated crash points: commit steps 0..2, then crash at every action k of step 3."""
    name = "enum_safe" if safe else "enum_inplace"
    seed = os.path.join(base, name, "seed")
    os.makedirs(os.path.join(seed, "objects"))
    os.makedirs(os.path.join(seed, "commits"))
    run = lambda root, steps, k: subprocess.run(
        [sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r}); "
         f"import f3_commit_primitive as f; f.writer({root!r}, {safe}, {steps})"],
        env={**os.environ, "CRASH_AT": str(k)}).returncode
    run(seed, 3, 0)
    k, visible_bad, recovered_bad, first = 0, 0, 0, None
    while True:
        k += 1
        trial = os.path.join(base, name, f"k{k}")
        shutil.copytree(seed, trial)
        if run(trial, 4, k) == 0:  # no crash: k is past the last action of step 3
            break
        VERIFIED.clear()
        _, viol = recover(trial)
        visible_bad += bool(viol)
        if viol and not first:
            first = f"k={k}: {viol[0]}"
        if not viol:  # recovery must continue to the same final head
            run(trial, 6, 0)
            VERIFIED.clear()
            head, viol2 = recover(trial)
            recovered_bad += bool(viol2) or head["t"] != 5
    print(f"H4 {'v0 protocol' if safe else 'in-place   '}: {k - 1} enumerated crash points in step 3 -> "
          f"torn/partial step visible: {visible_bad}; bad after recovery: {recovered_bad}; first: {first}")


def main():
    base = sys.argv[1]
    assert os.path.isdir(base) and not os.listdir(base), "pass an empty scratch dir"
    h1(base)
    h2(base, safe=True, kills=100)
    h2(base, safe=False, kills=100)
    h4(base, safe=True)
    h4(base, safe=False)
    shutil.rmtree(base, ignore_errors=True)
    os.makedirs(base)


if __name__ == "__main__":
    main()
