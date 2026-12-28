#!/usr/bin/env python3
"""O2: independent checker of a run directory (SPEC 6 and 7, TESTING 7).

Stdlib only, written from the SPEC, never from the Rust code.

    check.py RUN [--data FILE] [--snapshot-every K]   validate the store
    check.py RUN --golden GOLDEN          first divergent t, field and class
        [--replay-bin SUSPECT --golden-bin REF --data FILE [--replay-kernel K] [--replay-threads N]]
                                          materialize a divergent shard grad with `theseus trace`
    check.py RUN --data FILE --selftest   the 7 mutations on copies of RUN
"""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile

from plan import shard_ids


def tensors_of(model):
    """[(name, shape)] in canonical order (SPEC 5.1 item 1, 5.2 item 2)."""
    if model["kind"] == "mlp":
        return [("w1", [32, 64]), ("b1", [64]), ("w2", [64, 8]), ("b2", [8])]
    assert model["kind"] == "gpt", "unknown model kind %r" % model["kind"]
    d, f = model["d"], model["d_ff"]
    out = [("wte", [model["vocab"], d]), ("wpe", [model["ctx"], d])]
    for l in range(model["layers"]):
        out += [("b%d.%s" % (l, n), s) for n, s in (("ln1", [d]), ("wq", [d, d]), ("wk", [d, d]), ("wv", [d, d]),
                                                    ("wo", [d, d]), ("ln2", [d]), ("w1", [d, f]), ("w2", [f, d]))]
    return out + [("lnf", [d])]


def size(tensors):
    return sum(math.prod(shape) for _, shape in tensors)


def genesis_tensors(run):
    return tensors_of(json.loads(read(os.path.join(run, "genesis.json")))["model"])


def sha(b):
    return hashlib.sha256(b).hexdigest()


def canon(value):
    return json.dumps(value, separators=(",", ":")).encode()


def f32(hexbits):
    return struct.unpack("<f", struct.pack("<I", int(hexbits, 16)))[0]


def to32(x):
    """Round a double to binary32. Exact for one * or / of two binary32 values."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def bits(x):
    return "0x%08x" % struct.unpack("<I", struct.pack("<f", x))[0]


def read(path):
    with open(path, "rb") as f:
        return f.read()


def load_commits(run):
    """{t: bytes} of every well-formed name under commits/."""
    d = os.path.join(run, "commits")
    fd = os.open(d, os.O_RDONLY)  # protocol reader: fsync before listing
    os.fsync(fd)
    os.close(fd)
    return {int(n[:10]): read(os.path.join(d, n)) for n in os.listdir(d) if re.fullmatch(r"[0-9]{10}\.json", n)}


def segments(blob, tensors):
    """[(tensor, field, sha)] of a state object, or [] if it has a wrong length."""
    if len(blob) != 12 * size(tensors):
        return []
    out, at = [], 0
    for field in ("param", "m", "v"):
        for name, shape in tensors:
            n = 4 * math.prod(shape)
            out.append((name, field, sha(blob[at:at + n])))
            at += n
    return out


def needed_snapshots(head, k, steps):
    """The snapshots retention keeps: the newest at or below each retained commit."""
    return {t if t % k == 0 or t == steps else t - t % k for t in range(head + 1) if t > head - 4 or t % 50 == 0}


def check(run, data=None, k=1):
    """List of violations, in chain order."""
    errs = []
    raw = read(os.path.join(run, "genesis.json"))
    try:
        g = json.loads(raw)
    except ValueError:
        return ["genesis.json: unparsable"]
    if canon(g) != raw:
        errs.append("genesis.json: non-canonical JSON")
    if g.get("format") != "theseus.genesis/1" or g.get("spec") != "theseus-spec/1":
        return errs + ["genesis.json: unknown format or spec"]
    run_id, opt, batch, L = sha(raw), g["opt"], g["batch"], g["shards"]
    seed, records = int(g["seed"]), g["data"]["records"]
    if data and sha(read(data)) != g["data"]["sha256"]:
        errs.append("dataset: sha256 does not match genesis")

    tensors = tensors_of(g["model"])
    n_params = size(tensors)
    per_sample = g["model"]["ctx"] if g["model"]["kind"] == "gpt" else 1
    record = per_sample + 1 if g["model"]["kind"] == "gpt" else 132
    if (g["data"]["tokens_per_sample"], g["data"]["record_bytes"]) != (per_sample, record):
        errs.append("genesis.json: record shape does not match the model")
    commits = load_commits(run)
    if not commits:
        return errs + ["no commits"]
    head = max(commits)
    needed = needed_snapshots(head, k, g["steps"])
    prev_hash, p1, p2 = None, 1.0, 1.0
    for t in range(head + 1):
        if t not in commits:
            errs.append("gap at t=%d: commit missing" % t)
            prev_hash = None
            p1, p2 = to32(p1 * f32(opt["beta1"])), to32(p2 * f32(opt["beta2"]))
            continue
        b = commits[t]
        try:
            c = json.loads(b)
            canonical = canon(c) == b
            c["state"]["tensors"], c["opt"]["p1"]
        except (ValueError, KeyError, TypeError):
            errs.append("torn or unparsable commit at t=%d (%d bytes)" % (t, len(b)))
            prev_hash = sha(b)
            continue
        if not canonical:
            errs.append("non-canonical JSON at t=%d" % t)
        if c["format"] != "theseus.commit/1":
            errs.append("unknown commit format at t=%d" % t)
        if c["t"] != t:
            errs.append("t field %s does not match file t=%d" % (c["t"], t))
        if c["run"] != run_id:
            errs.append("run_id mismatch at t=%d" % t)
        if t - 1 in commits or t == 0:
            if c["parent"] != prev_hash:
                errs.append("parent chain broken at t=%d" % t)
        prev_hash = sha(b)

        if t > 0:
            p1, p2 = to32(p1 * f32(opt["beta1"])), to32(p2 * f32(opt["beta2"]))
        if (c["opt"]["p1"], c["opt"]["p2"]) != (bits(p1), bits(p2)):
            errs.append("beta-power recurrence broken at t=%d" % t)
        step = c["step"]
        if (step is None) != (t == 0):
            errs.append("step record presence wrong at t=%d" % t)
        if step:
            lr, warm, total, s_t = f32(opt["lr"]), opt["warmup"], g["steps"], t - 1
            if s_t < total:
                factor = to32((s_t + 1) / warm) if s_t < warm else to32((total - s_t) / (total - warm))
                if step["lr"] != bits(to32(lr * factor)):
                    errs.append("lr schedule wrong at t=%d" % t)
            else:
                errs.append("commit beyond T at t=%d" % t)
            if step["tokens"] != batch * g["data"]["tokens_per_sample"]:
                errs.append("token count wrong at t=%d" % t)
            if [h["s"] for h in step["shards"]] != list(range(L)):
                errs.append("shard list wrong at t=%d" % t)
            for h in step["shards"]:
                ids = shard_ids(seed, records, batch, L, s_t, h["s"])
                if h["samples"] != sha(struct.pack("<%dQ" % len(ids), *ids)):
                    errs.append("G2 violation at (t=%d, s=%d): samples hash differs from D_R" % (t, h["s"]))

        st = c["state"]
        if [(x["name"], x["shape"]) for x in st["tensors"]] != tensors or st["bytes"] != 12 * n_params:
            errs.append("tensor names or shapes wrong at t=%d" % t)
        if t == 0 and st["object"] != g["init"]:
            errs.append("C0 state is not genesis init")
        path = os.path.join(run, "objects", st["object"]) if re.fullmatch(r"[0-9a-f]{64}", st["object"]) else None
        if path and os.path.exists(path):
            blob = read(path)
            want = {(x["name"], f): x[f] for x in st["tensors"] for f in ("param", "m", "v")}
            bad = ["%s/%s" % (n, f) for n, f, h in segments(blob, tensors) if want.get((n, f)) != h]
            if sha(blob) != st["object"]:
                errs.append("object hash mismatch at t=%d, tensor %s (%d bytes)" % (t, ",".join(bad) or "?", len(blob)))
            elif bad:
                errs.append("tensor hash mismatch at t=%d, tensor %s" % (t, ",".join(bad)))
        elif t in needed:
            errs.append("missing state object at t=%d" % t)
    return errs


def max_rel(a, b):
    """SPEC 7.3: max|a-b| over the largest magnitude in one tensor, the measure F2 set the thresholds on.

    Not element by element: a near-zero element makes any reordering look large.
    """
    scale = max(max(map(abs, a)), max(map(abs, b)))
    return max(abs(x - y) for x, y in zip(a, b)) / scale if scale else 0.0


def split(values, tensors):
    """{name: values} of the tensors in one flat parameter vector."""
    out, at = {}, 0
    for name, shape in tensors:
        n = math.prod(shape)
        out[name], at = values[at:at + n], at + n
    return out


def by_delta(delta):
    if delta > 1e-3:
        return "semantic (delta=%.1e)" % delta
    if delta <= 1e-5:
        return "order, suspected (delta=%.1e)" % delta
    return "unclassified (delta=%.1e)" % delta


def replay_grad(golden, t, s, c, g, r):
    """SPEC 7.3 for a shard grad: recompute it from S_t with the reference and the suspect binary.

    Only the CLI is used. A delta counts only if both replays reproduce the committed hashes.
    """
    grads = []
    with tempfile.TemporaryDirectory() as tmp:
        for who, binary, kernel, threads in (("reference", r.golden_bin, "scalar", 1),
                                             ("suspect", r.replay_bin, r.replay_kernel, r.replay_threads)):
            out = os.path.join(tmp, who)
            # S_t is read from the golden run: the runs agree on every commit before t.
            p = subprocess.run([binary, "trace", golden, "--data", r.data, "--t", str(t - 1), "--shard", str(s),
                                "--kernel", kernel, "--threads", str(threads), "--dump", out],
                               capture_output=True, text=True)
            if p.returncode:
                return "unclassified (%s replay failed: %s)" % (who, p.stderr.strip())
            grads.append(read(out))
    want_run, want_golden = c["step"]["shards"][s]["grad"], g["step"]["shards"][s]["grad"]
    if sha(grads[0]) != want_golden:
        return "unclassified (reference replay does not reproduce golden)"
    if sha(grads[1]) == want_golden:
        return "provenance (replay reproduces golden: the committed grad is not this step's computation)"
    if sha(grads[1]) != want_run:
        return "unclassified (suspect replay does not reproduce the run)"
    tensors = genesis_tensors(golden)
    a, b = (split(struct.unpack("<%df" % size(tensors), x), tensors) for x in grads)
    return by_delta(max(max_rel(a[name], b[name]) for name, _ in tensors))


def classify(run, golden, t, field, c, g, replay=None):
    """SPEC 7.3 plus the identity and data classes of TESTING 6."""
    if field == "run":
        return "identity"
    if field.endswith("samples"):
        return "data"
    log = os.path.join(run, "log", "events.jsonl")
    # SPEC 7.2: only a parent, state or optimizer difference can be a recovery bug.
    if field.split(".")[0] in ("parent", "state", "opt") and os.path.exists(log):
        # every "recovered" after the first one is a restart
        restarts = re.findall(rb'"event":"recovered","head":([0-9]+)', read(log))[1:]
        if str(t - 1).encode() in restarts:
            return "commit/recovery"
    # SPEC 7.3: delta is measured on the divergent tensor and on nothing downstream of it.
    m = re.match(r"step\.shards\[(\d+)\]\.grad$", field)
    if m and replay:
        return replay_grad(golden, t, int(m.group(1)), c, g, replay)
    # scalars whose values the commit itself holds
    m = re.match(r"step\.(?:shards\[(\d+)\]\.)?(loss_sum|gnorm|kappa|lr)$", field)
    if m:
        x, y = (d["step"] if m.group(1) is None else d["step"]["shards"][int(m.group(1))] for d in (c, g))
        return by_delta(max_rel([f32(x[m.group(2)])], [f32(y[m.group(2)])]))
    m = re.match(r"state\.tensors\[([\w.]+)\]\.(param|m|v)$", field)
    if not m:
        return "unclassified (divergent tensor not retained)"
    objs = [os.path.join(d, "objects", x["state"]["object"]) for d, x in ((run, c), (golden, g))]
    if not all(os.path.exists(p) for p in objs):
        return "unclassified (state object pruned)"
    tensors = genesis_tensors(golden)
    n = size(tensors)
    a, b = [struct.unpack("<%df" % (3 * n), read(p)) for p in objs]
    at = ("param", "m", "v").index(m.group(2)) * n
    a, b = (split(x[at:at + n], tensors)[m.group(1)] for x in (a, b))
    return by_delta(max_rel(a, b))


def first_field(c, g):
    """The first differing field, in the order of SPEC 7.2."""
    for key in ("run", "parent"):
        if c[key] != g[key]:
            return key
    a, b = c["step"] or {}, g["step"] or {}
    pairs = list(zip(a.get("shards", []), b.get("shards", [])))
    for name in ("samples", "grad", "loss_sum"):
        for x, y in pairs:
            if x[name] != y[name]:
                return "step.shards[%d].%s" % (x["s"], name)
    for name in ("loss_sum", "gnorm", "kappa", "lr", "tokens"):
        if a.get(name) != b.get(name):
            return "step." + name
    if c["opt"] != g["opt"]:
        return "opt"
    for x, y in zip(c["state"]["tensors"], g["state"]["tensors"]):
        for f in ("param", "m", "v"):
            if x[f] != y[f]:
                return "state.tensors[%s].%s" % (x["name"], f)
    return "bytes"


def diff(run, golden, replay=None):
    a, b = load_commits(run), load_commits(golden)
    for t in sorted(b):
        if t not in a:
            break
        if a[t] != b[t]:
            try:
                c, g = json.loads(a[t]), json.loads(b[t])
                field = first_field(c, g)
            except (ValueError, KeyError, TypeError):
                return (t, "unparsable", "commit/recovery")
            return (t, field, classify(run, golden, t, field, c, g, replay))
    extra = sorted(set(a) - set(b))
    return (extra[0], "extra commit", "commit/recovery") if extra else None


def rewrite(path, edit, spaced=False):
    c = json.loads(read(path))
    edit(c)
    with open(path, "wb") as f:
        f.write(json.dumps(c).encode() if spaced else canon(c))


def selftest(run, data):
    def commit(d, t):
        return os.path.join(d, "commits", "%010d.json" % t)

    head = max(load_commits(run))
    k = head // 2
    (_, first), (second, _) = genesis_tensors(run)[:2]

    def delete(d):
        os.unlink(commit(d, k))

    def swap(d):
        a, b = read(commit(d, k)), read(commit(d, k + 1))
        open(commit(d, k), "wb").write(b)
        open(commit(d, k + 1), "wb").write(a)

    def flip(d):
        path = os.path.join(d, "objects", json.loads(read(commit(d, head)))["state"]["object"])
        blob = bytearray(read(path))
        blob[4 * math.prod(first) + 1] ^= 1  # inside the second tensor
        open(path, "wb").write(blob)

    def samples(d):
        rewrite(commit(d, k), lambda c: c["step"]["shards"][3].update(samples="0" * 64))

    def spaces(d):
        rewrite(commit(d, k), lambda c: None, spaced=True)

    def seed(d):
        rewrite(os.path.join(d, "genesis.json"), lambda g: g.update(seed=str(int(g["seed"]) + 1)))

    def fork(d):
        c = json.loads(read(commit(d, head)))
        c["t"], c["parent"] = head + 1, sha(read(commit(d, head - 1)))
        open(commit(d, head + 1), "wb").write(canon(c))

    cases = [
        ("delete commit k", delete, "gap at t=%d" % k),
        ("swap two commits", swap, "parent chain broken at t=%d" % k),
        ("flip a state byte", flip, "object hash mismatch at t=%d, tensor %s/param" % (head, second)),
        ("edit a samples hash", samples, "G2 violation at (t=%d, s=3)" % k),
        ("re-serialize with spaces", spaces, "non-canonical JSON at t=%d" % k),
        ("change genesis seed", seed, "run_id mismatch at t=0"),
        ("append with parent t-1", fork, "parent chain broken at t=%d" % (head + 1)),
    ]
    passed = 0
    clean = check(run, data)
    assert not clean, "selftest needs a good store: %s" % clean[:3]
    with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(run))) as tmp:
        for i, (name, mutate, want) in enumerate(cases):
            d = os.path.join(tmp, str(i))
            shutil.copytree(run, d)
            mutate(d)
            errs = check(d, data)
            found = next((e for e in errs if e.startswith(want)), None)
            passed += found is not None
            print("%-26s %s" % (name, found or "NOT DETECTED, got %s" % errs[:3]))
    print("selftest: %d/%d" % (passed, len(cases)))
    return passed == len(cases)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--data")
    ap.add_argument("--golden")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--snapshot-every", type=int, default=1, help="the cadence of the run")
    ap.add_argument("--replay-bin", help="suspect theseus binary; needs --golden, --golden-bin and --data")
    ap.add_argument("--golden-bin", help="reference theseus binary")
    ap.add_argument("--replay-kernel", default="avx2", choices=("scalar", "avx2"), help="of the suspect run")
    ap.add_argument("--replay-threads", type=int, default=1, help="of the suspect run")
    a = ap.parse_args()
    if a.replay_bin and not (a.golden and a.golden_bin and a.data):
        ap.error("--replay-bin needs --golden, --golden-bin and --data")
    if a.selftest:
        return 0 if selftest(a.run, a.data) else 1
    if a.golden:
        d = diff(a.run, a.golden, a if a.replay_bin else None)
        head = max(load_commits(a.run), default=-1)
        print("DIVERGENCE t=%d field=%s class=%s" % d if d else "identical to golden up to t=%d" % head)
        return 1 if d else 0
    errs = check(a.run, a.data, a.snapshot_every)
    for e in errs[:20]:
        print(e)
    print("check: %d violation(s)" % len(errs) if errs else "check: OK head t=%d" % max(load_commits(a.run)))
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
