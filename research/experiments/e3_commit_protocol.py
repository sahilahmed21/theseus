"""E3: exhaustive crash-point injection for a training-step commit protocol,
plus an independent history checker.

The runtime is a single-process simulation of a distributed step:
  plan -> per-worker logical-shard gradients -> fenced, deduped messages ->
  canonical tree reduce -> sharded Adam (one owner per optimizer shard) ->
  new immutable shard versions -> manifest -> atomic HEAD compare-and-swap.

Durable store semantics (assumed): put(key) is atomic per object; HEAD CAS is
atomic. Everything else is volatile and lost on crash.

Variants
  theseus     versioned shards + manifest + HEAD CAS, generation fencing, dedupe
  inplace     shard owners overwrite shard/k/latest before the commit point
  no_fence    accepts messages from an older generation
  no_dedupe   sums a duplicated message twice

Faults
  crash at every action index of the run (one crash per trial)
  a stale message from the previous generation delivered after recovery
  a duplicate gradient message
  membership changes (W = 4 -> 2 -> 8 -> 1) between steps

Checker: reads only durable manifests and the run spec. It recomputes every
committed step sequentially, S_{t+1} = F(S_t, B_t, R_t), and compares shard
hashes and per-logical-shard gradient hashes. It reports the first divergent
step, optimizer shard and logical data shard.

Run: python3 -I research/experiments/e3_commit_protocol.py
"""
import hashlib
import numpy as np

SEED, D, L, K, T, PER = 7, 1024, 8, 4, 10, 16
W_SCHEDULE = {0: 4, 3: 2, 5: 8, 8: 1}  # step -> data-parallel width from that step
POLICIES = [(0, (0.8, 0.2))]            # (effective_step, mixture over 2 sources)
B1, B2, LR, EPS = np.float32(0.9), np.float32(0.999), np.float32(1e-2), np.float32(1e-8)
SOURCES = [np.random.default_rng(100 + s).standard_normal(D).astype(np.float32) for s in range(2)]


def h(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def philox(*counter):
    """Counter-based RNG: a pure function of (seed, counter). No RNG state to checkpoint."""
    return np.random.Generator(np.random.Philox(key=SEED, counter=list(counter) + [0] * (4 - len(counter))))


def policy_at(step, policies):
    return max((p for p in policies if p[0] <= step), key=lambda p: p[0])


def logical_batch(step, l, policies):
    """B_t restricted to logical shard l: a pure function of (seed, step, l, policy log)."""
    eff, mix = policy_at(step, policies)
    r = philox(step, l, 1)
    src = (r.random(PER) >= mix[0]).astype(int)
    x = r.standard_normal((PER, D)).astype(np.float32)
    y = np.einsum("nd,nd->n", x, np.stack([SOURCES[s] for s in src])).astype(np.float32)
    keep = (r.random(PER) > 0.1).astype(np.float32)  # R_t: sample dropout keyed by counter
    return x, y, keep, src


def shard_grad(w, step, l, policies):
    x, y, keep, _ = logical_batch(step, l, policies)
    err = (x @ w - y) * keep
    return (x.T @ err / np.float32(L * PER)).astype(np.float32)


def tree(xs):
    xs = list(xs)
    while len(xs) > 1:
        xs = [xs[i] + xs[i + 1] for i in range(0, len(xs), 2)]
    return xs[0]


def adam_shard(p, m, v, g, t):
    m = B1 * m + (1 - B1) * g
    v = B2 * v + (1 - B2) * g * g
    p = p - LR * (m / (1 - B1 ** t)) / (np.sqrt(v / (1 - B2 ** t)) + EPS)
    return p.astype(np.float32), m.astype(np.float32), v.astype(np.float32)


def sl(k):
    return slice(k * D // K, (k + 1) * D // K)


def genesis():
    p = philox(0, 0, 9).standard_normal(D).astype(np.float32) * np.float32(0.01)
    return p, np.zeros(D, np.float32), np.zeros(D, np.float32)


class Crash(Exception):
    pass


class Runtime:
    def __init__(self, variant, crash_at=None, stale_at=None, dup_at=None, w_schedule=W_SCHEDULE):
        self.variant, self.crash_at, self.stale_at, self.dup_at = variant, crash_at, stale_at, dup_at
        self.w_schedule = w_schedule
        self.store = {}          # durable
        self.actions = 0
        self.gen = 0
        self.crashed = False
        p, m, v = genesis()
        for k in range(K):
            self.put(self.shard_key(k, 0), (p[sl(k)], m[sl(k)], v[sl(k)]))
        self.put("manifest/0", {"step": 0, "shards": [self.shard_key(k, 0) for k in range(K)],
                                "shard_hash": [h(np.concatenate([p[sl(k)], m[sl(k)], v[sl(k)]])) for k in range(K)],
                                "policies": list(POLICIES), "gen": 0})
        self.store["HEAD"] = 0

    def shard_key(self, k, step):
        return f"shard/{k}/latest" if self.variant == "inplace" else f"shard/{k}/{step}/g{self.gen}"

    def act(self):
        self.actions += 1
        if self.actions == self.crash_at:
            raise Crash()

    def put(self, key, val):
        self.store[key] = val

    def load(self):
        man = self.store[f"manifest/{self.store['HEAD']}"]
        parts = [self.store[key] for key in man["shards"]]
        return man, [np.concatenate([q[i] for q in parts]) for i in range(3)]

    def step(self, t, policies):
        """Execute step t -> t+1. Returns when HEAD == t+1."""
        man, (p, m, v) = self.load()
        assert man["step"] == t
        W = policy_at(t, list(self.w_schedule.items()))[1]
        owners = {w: list(range(w * L // W, (w + 1) * L // W)) for w in range(W)}
        inbox = []
        for w, shards in owners.items():               # workers compute and send
            self.act()
            for l in shards:
                inbox.append((self.gen, t, l, shard_grad(p, t, l, policies)))
        if self.dup_at == t:
            inbox.append(inbox[0])
        if self.stale_at == t and self.gen > 0:   # zombie worker of the dead generation answers late
            inbox.insert(0, (self.gen - 1, t, 0, shard_grad(np.zeros(D, np.float32), t, 0, policies)))
        self.act()                                     # reducer: fence, dedupe, canonical reduce
        got = {}
        extra = []
        for gen, step, l, g in inbox:
            if self.variant != "no_fence" and (gen != self.gen or step != t):
                continue
            if l in got and self.variant != "no_dedupe":
                continue
            if l in got:
                extra.append(g)
            else:
                got[l] = g
        assert sorted(got) == list(range(L)), "missing logical shard: step must not commit"
        gsum = tree([got[l] for l in range(L)])
        for e in extra:
            gsum = gsum + e
        new_keys, shard_hash = [], []
        for k in range(K):                             # each optimizer-shard owner
            self.act()
            q = adam_shard(p[sl(k)], m[sl(k)], v[sl(k)], gsum[sl(k)], np.float32(t + 1))
            key = self.shard_key(k, t + 1)
            self.put(key, q)
            new_keys.append(key)
            shard_hash.append(h(np.concatenate(q)))
        self.act()                                     # coordinator writes manifest
        self.put(f"manifest/{t + 1}", {"step": t + 1, "shards": new_keys, "shard_hash": shard_hash,
                                       "policies": list(policies), "gen": self.gen, "W": W,
                                       "grad_hash": {l: h(got[l]) for l in range(L)}})
        self.act()                                     # commit point: HEAD CAS t -> t+1
        assert self.store["HEAD"] == t
        self.store["HEAD"] = t + 1

    def run(self):
        while self.store["HEAD"] < T:
            t = self.store["HEAD"]
            try:
                self.step(t, POLICIES)
            except Crash:
                self.crashed = True
                self.gen += 1                          # recovery: new generation, volatile state gone
        return self


def check(store):
    """Independent checker: sequential re-execution against durable manifests only."""
    p, m, v = genesis()
    head = store["HEAD"]
    man = store[f"manifest/{head}"]
    for k in range(K):
        if h(np.concatenate(store[man["shards"][k]])) != man["shard_hash"][k]:
            return f"HEAD step {head}: optimizer shard {k} durable bytes do not match committed manifest"
    for t in range(head):
        man = store[f"manifest/{t + 1}"]
        grads = [shard_grad(p, t, l, man["policies"]) for l in range(L)]
        for l in range(L):
            if h(grads[l]) != man["grad_hash"][l]:
                return f"step {t}: logical shard {l} gradient differs from spec"
        gsum = tree(grads)
        nxt = [adam_shard(p[sl(k)], m[sl(k)], v[sl(k)], gsum[sl(k)], np.float32(t + 1)) for k in range(K)]
        for k in range(K):
            if h(np.concatenate(nxt[k])) != man["shard_hash"][k]:
                return f"step {t}: optimizer shard {k} differs from spec (manifest)"
        p, m, v = [np.concatenate([q[i] for q in nxt]) for i in range(3)]
    return "OK"


def main():
    golden = Runtime("theseus").run()
    total = golden.actions
    print(f"golden run: {T} steps, {total} crash points, checker: {check(golden.store)}")
    gp = golden.load()[1][0]
    single = Runtime("theseus", w_schedule={0: 1}).run()
    print(f"elastic W schedule {W_SCHEDULE} vs fixed W=1, final params bitwise equal: "
          f"{np.array_equal(gp, single.load()[1][0])}")

    for variant in ("theseus", "inplace"):
        bad = []
        for c in range(1, total + 1):
            r = Runtime(variant, crash_at=c).run()
            res = check(r.store)
            same = np.array_equal(r.load()[1][0], gp)
            if res != "OK" or not same:
                bad.append((c, res, same))
        print(f"\n[{variant}] crash at each of {total} points: {total - len(bad)} pass, {len(bad)} fail")
        for c, res, same in bad[:3]:
            print(f"   crash@{c}: checker={res!r}, final==golden: {same}")

    for variant in ("theseus", "no_fence"):
        r = Runtime(variant, crash_at=golden.actions // 2, stale_at=6).run()
        print(f"\n[{variant}] crash + late message from dead generation: checker={check(r.store)!r}")
    for variant in ("theseus", "no_dedupe"):
        r = Runtime(variant, dup_at=6).run()
        print(f"[{variant}] duplicate gradient message at step 6: checker={check(r.store)!r}")

    # cost: durable bytes per step
    man_bytes = len(repr(golden.store["manifest/5"]).encode())
    state_bytes = 3 * D * 4
    print(f"\ncost per step: state bytes rewritten {state_bytes}, manifest bytes {man_bytes}")


if __name__ == "__main__":
    main()
