# Why Theseus is designed this way

Date: 2026-12-25. Short answers to the questions a skeptical reviewer would ask. Each answer names its evidence. Full decision records are in `ARCHITECTURE.md` §5.

### Why own the kernels instead of using OpenBLAS or MKL?
Stock BLAS changes bits when the thread count or kernel family changes, so the hash oracle would fire on noise.
- OpenBLAS 0.3.29 here: 9 of 11 shapes change with thread count, and 11 of 11 with non-FMA kernels. Batch invariance fails at M ≤ 8 even at 1 thread [Verified M1].
- Our canonical kernel: 380 of 380 variants bitwise, at 0.37–0.85× OpenBLAS single-thread before any packing [Verified M2].

### Why own exp and log?
- glibc `expf` disagrees with our exp on 0.456% of all f32 inputs [Verified F1].
- A different libm (musl, macOS) would silently change softmax.
- Our exp and log are bitwise identical in scalar and AVX2 over all 2³² inputs.

### Why does every op have one fixed evaluation order, even where a faster order exists?
Bits are a function of data, arithmetic rules, the evaluation tree and input grouping (merge study §12). Fix all four and determinism becomes a property of the spec, provable per operation. Leave any of them free and it becomes a property of luck.

On CPU, fixing the order costs only split-K, which CPUs barely need (M2).

### Why fix L logical shards instead of splitting the batch by W?
- The gradient sum over shards then has a fixed tree whatever W is.
- W = 3 with L = 8 is bitwise identical to W = 1 [Verified F2], so W does not have to divide L.
- Splitting a shard further changes 68% of elements [Verified E7], so the shard is atomic.

### Why `link(2)` and not `rename(2)` as the commit point?
- `rename` overwrites. In 8-way races it produced 0 single winners in 200 rounds; `link` produced 200 of 200 [Verified F3 H1].
- We need first-writer-wins, plus a way to notice that a second writer had different bytes. `link` + EEXIST + compare gives both.

### Why not SQLite, which is crash-safe and well tested?
- It would work. But it hides the very protocol the project studies, behind a C dependency.
- The file protocol is three syscalls with an order you can see in strace (`TESTING.md` §4.4) and inspect with `ls`.
- SQLite is the planned fallback if the power-loss study (M4) finds a defect the file protocol cannot fix.

### Why commit every step?
- The commit costs about 2F/(BW·T): ≈ 0.5% of a GPT step on this machine (E5: 903 MB/s fsynced; M2: ~20 GFLOP/s).
- In return, recovery replays at most one step, and divergence is localized by a linear diff of commit records, with no bisection.
- For the tiny slice net the commit dominates step time. That is fine for tests.

### Why exchange gradients through files instead of over the pipes?
- Files survive a coordinator crash and get reused, which is the strongest determinism test: a step is completed by different processes, kernels and W than it started with.
- Duplicates dedupe by address.
- A duplicate with different bytes is caught at publish.
- Pipes would make every one of these properties a new protocol feature.

### Why no generation numbers?
- A gradient is stored at the hash of the commit it was computed from, so a stale gradient has a different name.
- Under G1 that hash is unique per t within a run. So fencing by commit hash is defence in depth: it keeps runs that share a scratch directory, or a determinism failure, from silently mixing (NC-3).
- Generation numbers would need durable increments and a check in every reader, for no extra protection.

### Why a lock, if split-brain is "harmless"?
It is only partly harmless. The design review found a real race (AR-3):
1. A new coordinator runs GC and deletes an object that a stale coordinator has fsynced but not yet committed.
2. The stale coordinator then links a commit record that points at nothing.

Commit safety does not depend on the lock (link CAS plus compare). Garbage collection does, so GC requires the lock.

The lock target is `genesis.json`, because a separate lock file can be deleted and re-created, which yields two locks (AR-9).

### Why no leases or timeouts for safety?
- Leases make safety depend on bounded pauses and synchronized clocks.
- Here, timeouts only trigger re-dispatch, and a duplicate execution is harmless by construction.
- The cost is that a SIGSTOPped coordinator holding the lock stalls the run until someone kills it. That is a liveness loss we accept on a single host.

### Why are messages only hints?
If a message can never cause a write that a reader will select, losing, duplicating or reordering messages can cost time but never correctness. That removes a whole class of protocol bugs, and the fuzz test proves it (`TESTING.md` §4.3).

### Why are floats stored as bit strings in JSON?
- An independent checker in another language parses a decimal into f64 and then f32, which can double-round.
- The checker must never disagree with the runtime because of parsing.

### Why a Python checker?
Independence. A checker built from the runtime's own crates confirms the runtime's own mistakes. The checker reimplements the formats, Philox and the plan, but none of the numerics. The numerics are covered by the f64 oracle and the kernel conformance tests.

### Why do negative controls matter more than passing tests?
- A harness that never fails proves nothing.
- Random kill -9 caught the in-place bug only 3 times in 100, while enumerated crash points caught it at 19 of 20 [Verified F3].
- F2's order bug hid exactly at W = 8.
- Every test in this plan must first show that it can fail.

### Why not claim GPU or cross-machine determinism?
- It is not tested here.
- GPU kernels need split-K or atomics, and OPEN-1B pays about 5–7× for reproducible GPU kernels [Doc].
- V1 promises the platform it can test (SPEC P) and lists everything else as a non-guarantee (SPEC §8).

### Why is the slice an MLP and not a small GPT?
The slice must validate the architecture: processes, protocol, store, oracles and harness. The MLP uses every primitive class except embedding scatter and attention, and it runs a full chaos campaign in about an hour. If the architecture is wrong, we find out before writing attention backward passes that would then need rework.
