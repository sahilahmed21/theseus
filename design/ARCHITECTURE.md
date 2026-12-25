# Theseus architecture v1 (proposed, awaiting approval)

Date: 2026-12-25. This document describes what we will build. Nothing in it is implemented yet. The contract it must satisfy is `SPEC.md`; faults are in `FAILURE_MODEL.md`, tests in `TESTING.md`, stages in `PLAN.md`, rationale in `WHY.md`.

Labels: **[Verified]** measured here, **[Doc]** primary source, **[Assumed]** untested, **[Decision]** chosen here.

---

## 1. Current-state baseline (what actually exists)

| Artifact | What it is | What it proves | What it does not prove |
|---|---|---|---|
| `research/experiments/e3_commit_protocol.py` | Python simulation of manifest + HEAD CAS with 112 crash points | The protocol shape survives action-level crashes; the checker localizes injected bugs [Verified] | Real processes, real files, torn writes, timing |
| `research/experiments/f3_commit_primitive.py` | Real-file commit on ext4 with `os.link`, process kill -9 and enumerated crash points | `link` gives one winner in 200 of 200 races while `rename` gives one in 0 of 200; the v0 protocol exposed a torn state at 0 of 26 points, the in-place protocol at 19 of 20 [Verified] | Power loss; a Rust implementation; multiple writers of state |
| `research/experiments/m2_canon_kernels/` (Rust) | Canonical GEMM (NN only), SUM8, split-K negative control, bench | Bitwise invariance across threads, scalar/AVX2, K-block and batch: 380 of 380 variants [Verified] | Transposed layouts, packing, full training step |
| `m2_canon_kernels/src/bin/f1_transcendentals.rs` | Spec-owned exp/log, scalar and AVX2 | 0 mismatches over 2³² inputs; within 0.94 and 2.85 ULP [Verified] | tanh, softmax and CE as composed ops |
| `research/experiments/f2_shard_bug_classifier.py` | NumPy logical-shard gradient | W-invariant gradient for W ∈ {2, 3, 4, 8}; separates the order class from the semantic class [Verified] | The Rust kernels; the optimizer |
| E1, E4–E10 | Reduction order, curricula, commit cost, BLAS variance, HF probes | Background evidence (see the research report) | - |
| Runtime, store, worker processes, checker on a real format | **None** | - | - |

**Established decisions that still hold:**
- immutable versions and a single commit point (E3, F3);
- the logical shard as the atomic unit (E7);
- owned kernels with no split-K (M1, M2);
- owned transcendentals (F1);
- global normalization (F2);
- the publish order of objects before the manifest (F3).

**Decisions withdrawn here:**
- generation numbers;
- "W must divide L";
- snapshot-every-N with replay;
- ZeRO-sharded optimizer owners in V1;
- the float ring all-reduce;
- curricula in V1;
- "split-brain is harmless" without qualification.

Each is justified in §5 or §8.

**Weaknesses carried into this phase:**
- Every commit experiment is Python. The Rust store must re-verify the H1 race.
- F-power is tested only against the POSIX persistence model of `tools/power.py`, not on real hardware.
- No transposed GEMM, optimizer or full step exists yet.

## 2. Requirements for this phase

Mandatory (from the brief and SPEC):
- real worker processes;
- deterministic arithmetic;
- atomic commits;
- crash recovery;
- a golden-run hash oracle;
- an elastic W schedule and a kernel switch;
- enumerated plus random kill -9;
- negative controls;
- a tiny network first, then GPT.

Optional: power-loss testing (planned M4), dual execution, f64 classifier, cost-of-exactness chart (M6).

Constraints:
- ₹0, a single laptop: Intel Core Ultra 7 255U, 14 threads, AVX2 + FMA, ext4.
- CPU only. No external services.

No throughput target is set. Evidence only says commit cost should stay well under the step time: 2F/(BW·T) ≈ 0.54% for a GPT step [Verified inputs from E5 and M2; the ratio itself is analytic].

## 3. Target architecture

### 3.1 Components

```
                        tools/ (Python, independent; never imports runtime code)
                 ┌───────────┬──────────────┬──────────────┐
                 │ check.py  │ oracle_f64.py│  chaos.py    │──── spawns / kills / SIGSTOPs
                 └─────┬─────┴──────┬───────┴──────┬───────┘     processes, writes control.json
                       │ reads      │ reads        │
   ┌───────────────────▼────────────▼──────────────▼─────────────────────────────┐
   │                         run directory (the only shared state)                 │
   │ genesis.json  objects/<sha>  commits/<t>.json  scratch/<C>/<s>.grad  log/     │
   └──────▲────────────────▲───────────────────────────────▲────────────────────┘
          │ publish state, │ read grads                     │ publish grads (scratch only)
          │ commits (lock) │                                │ read state, commits, data
   ┌──────┴────────────────┴──────┐   pipes (hints only)   ┌┴─────────────────────────┐
   │ theseus coordinator          │──── task {C,t,[s]} ───▶│ theseus worker × W         │
   │ (1 process, holds flock)     │◀─── done {s} / err ────│ (stateless, exec'd child,  │
   │ plan · dispatch · reduce ·   │                        │  own kernel + threads)     │
   │ clip · AdamW · commit · GC   │                        └───────────────────────────┘
   └──────────────┬───────────────┘
                  │ links against
   ┌──────────────▼───────────────────────────────────────────────────────────────┐
   │ theseus-bits (pure crate): kernels, model fwd/bwd, PAIR, AdamW, Philox, plan  │
   │ no fs/time/env/libm/HashMap; scalar + AVX2 + *_ref; everything that sets bits │
   └──────────────────────────────────────────────────────────────────────────────┘
```

| Component | Responsibility | Owns (authoritative) | Depends on | Side effects | Failure boundary |
|---|---|---|---|---|---|
| **theseus-bits** (library) | Every computation that determines a bit: DOT/SUM8/PAIR/CHAIN, exp/log/tanh, MLP (later GPT) forward and backward, reduce, clip, AdamW, LR schedule, Philox, Feistel, plan `D_R(t)` | Nothing at runtime. It owns the **definition** of F_R, with SPEC §4–5 | `core`/`std::thread` only | None. Pure functions; thread count is an argument | Panics on contract violation (shape, MXCSR); never does I/O |
| **store** (module in the `theseus` crate) | `publish`, `read_verified`, `scan` (fsync then list), `fsync_dir`, tmp management, GC | The on-disk format, SPEC §6 | std::fs, sha2 | Files | Returns typed errors; never panics on bad disk data |
| **coordinator** (`theseus run`) | Recovery, planning, dispatch, liveness (timeouts, respawn), reduce, optimizer, commit, side effects, GC, applying `control.json` | **The head** (by being the only committer) and its worker pool; reads authoritative state only from the store | bits, store | Commits, log lines, child processes | A crash at any point is safe (G6). Value faults are not contained (N8) |
| **worker** (`theseus worker`, exec'd by the coordinator) | Compute shard gradients for (C, s) | Nothing durable. Its in-memory cache of S_t keyed by commit hash is valid by content addressing | bits, store (read-only + scratch publish) | Scratch files only | A crash, hang or zombie affects liveness only (G5) |
| **tools/check.py** | Independent G1–G4, G9 checks; golden diff; first divergence; classification | Nothing | Python stdlib + numpy | Report | Reads only; independent implementation of the plan and the formats |
| **tools/oracle_f64.py** | Math oracle: f64 recomputation of a step from S_t; gradcheck | Nothing | numpy | Report | Tolerance-based (SPEC N3) |
| **tools/chaos.py** | Fault injection and campaigns | Campaign results | subprocess, os | Kills, SIGSTOP, control.json writes | Outside the system under test |

Why two crates and not one [Decision D2]: the bits/plumbing boundary is the determinism boundary. Putting every bit-relevant computation in a crate where `std::fs`, `std::time`, `std::env`, libm methods and `HashMap` are banned by lint turns review question 1 of the decision checklist (`research/SPEC_PROMISES.md` §7, "can a physical quantity reach a bit?") into a compile-time check.

### 3.2 State ownership (single source of truth for each item)

| State | Source of truth | Writer | Derived copies | Consistency rule |
|---|---|---|---|---|
| R | `genesis.json` | `init` (publish-once) | In memory in every process | All processes verify `SHA-256(genesis) = run_id` from the commit they read |
| S_t (θ, m, v) | `objects/<sha>` named by `commits/<t>` | Coordinator | Worker cache keyed by commit hash | Content addressing: a copy is valid iff its hash matches |
| p₁, p₂, step record | `commits/<t>.json` | Coordinator | - | Immutable after link |
| Head | max t in `commits/` (after fsync) | Coordinator (link) | Coordinator memory | Recomputed by `scan` at recovery; after that only the coordinator advances it |
| Data position, RNG position | **Not stored**: functions of (R, t) | - | - | The checker recomputes them |
| Shard gradients | `scratch/<C>/<s>.grad` | Any worker, or a duplicate | Coordinator memory during reduce | Content hash in the header; publish-once byte compare |
| Worker pool, assignments, timeouts | Coordinator memory | Coordinator | `log/` | Physical; lost on crash; rebuilt |
| Desired W, kernels, threads | `control.json` | Harness or operator | Coordinator memory | Read at step boundaries; physical |

There is no mutable state duplicated across components without a hash binding it to its source.

### 3.3 Primary flow: one step (W = 3, L = 8)

```
coordinator                             store                         workers w0,w1,w2
    │ head = C_t (hash h_t), S_t in memory
    │ plan = D_R(t) (pure) ; need = {s : scratch/h_t/s.grad missing/invalid}
    │── task{h_t,t,[0,3,6]} ───────────────────────────────────────────▶ w0
    │── task{h_t,t,[1,4,7]} ───────────────────────────────────────────▶ w1
    │── task{h_t,t,[2,5]}   ───────────────────────────────────────────▶ w2
    │                                     ◀─ read commits/t, objects/S_t (verify, cache)
    │                                     ◀─ publish scratch/h_t/s.grad (link, no fsync)
    │◀────────────────────────────────────────────────────── done{s} (hint)
    │ read_verified(scratch/h_t/s.grad) for each s; any failure ⇒ re-dispatch s
    │ G = PAIR(g_0..g_7)/N ; finite? ; clip ; AdamW ⇒ S_{t+1}, p1', p2'
    │── write tmp, fsync ─▶ publish objects/<sha(S_{t+1})> ; fsync(objects/)
    │── write manifest tmp, fsync ─▶ link commits/<t+1>   ◀── COMMIT POINT (G3)
    │── fsync(commits/)                                   ◀── DURABLE (G7)
    │ side effects(t+1) ; GC scratch/h_t ; apply control.json ; next step
```

Synchronous versus asynchronous:
- The step is a **barrier**: synchronous data parallelism. That barrier is a free consistent cut (research §13.1).
- Dispatch is asynchronous. Messages are hints, and the coordinator waits on the store, not on messages: a missing `done` costs time, never correctness.

### 3.4 Consequential failure path: coordinator killed after the link and before the dir fsync, with a zombie worker

1. The coordinator links `commits/<t+1>`, then gets SIGKILL. The kernel releases the flock and closes the pipes. Workers w0 and w1 get EOF and exit. Worker w2 was SIGSTOPped by the harness, so it stays alive.
2. The harness starts a new coordinator. It:
   - takes the flock (`try_lock` succeeds);
   - fsyncs `commits/`, which makes C_{t+1} durable;
   - scans and validates the chain (parents, state hash) and checks R against config;
   - takes head = t+1, removes `tmp/*`, GCs scratch for every commit except the head;
   - re-emits the side effects for t+1 (at-least-once, keyed by t);
   - spawns workers.
3. w2 resumes. It finishes computing shard 5 for h_t and publishes `scratch/h_t/0005.grad`. GC may already have removed that directory, in which case the publish fails with ENOENT and w2 logs it. Otherwise it writes a file nobody reads; the next GC removes it. Its stdout pipe is closed, so it gets EPIPE and exits.
4. Every step t+1 is computed from `h_{t+1}`. No reader can select w2's file because its address names h_t (G5).
5. The final head hash equals golden (G1). If recovery itself is killed, it is simply repeated: recovery never writes anything but tmp cleanup, GC and an fsync.

### 3.5 Recovery protocol (`coordinator::recover`)

```
R0  open genesis.json; try_lock(exclusive) or exit 2
R1  verify genesis: canonical JSON, format and spec versions known; run_id = sha256(bytes)
R2  config R' = build_genesis(config); if R' bytes != genesis bytes: exit 2 (G9)
R3  fsync(commits/); list names; validate each name; sort by t
R4  for t = 0..n: parse canonical; t == index; run == run_id; parent == sha256(prev bytes)
    any failure ⇒ exit 5 with "commit t invalid: <reason>"    (fail closed; never truncate)
R5  head = C_n; read_verified(objects/<head.state.object>); verify per-tensor hashes
    head record has no child hash binding it: if C_{n-1}'s state is retained, re-execute step n-1
    and byte-compare the result with C_n (added after M2; exit 5 on mismatch)
    head object missing/corrupt ⇒ exit 5 ("head state unavailable"; repair is M6 optional)
R6  delete tmp/* and scratch/tmp/*; delete scratch/<c> for c != hash(C_n); GC objects (§4.5)
R7  emit side effects for head (idempotent, keyed by t)
R8  spawn workers per control.json or CLI; enter the step loop
```

Recovery cost is O(n) manifests plus one state hash. That is acceptable to about 10⁵ steps; the scaling trigger is in §9.

### 3.6 Correctness invariants (each is enforced by construction and checked by a test)

| ID | Invariant | Enforced by | Checked by |
|---|---|---|---|
| I1 | `commits/<t>` is created only by `link` from an fsynced file, after its state object and `objects/` are fsynced | store::commit is the only function that creates commit names | Enumerated failpoints; strace order test (`TESTING.md` §4.4) |
| I2 | No file under `objects/`, `commits/`, `scratch/` or `genesis.json` is ever modified after its name exists | publish-once; no API opens a final name for writing | grep in CI for write-mode opens outside `store::tmp`; LazyFS later |
| I3 | Every byte read from the store is hash-verified before use | `read_verified` is the only read API for objects and grads | Corrupt-a-byte injection test |
| I4 | A commit record contains only logical values | The commit struct has no physical fields; byte-compare across physical runs | G1 matrix |
| I5 | The reducer uses exactly one gradient per s ∈ [0, L), each from the address `(h_t, s)` | `reduce(h_t)` takes `[Grad; L]` built by index | Dedupe and no-fence negative controls |
| I6 | Only the flock holder deletes anything | GC and cleanup functions take `&RunLock` | Type check; two-coordinator test |
| I7 | Side effects for t happen after t is durable | `on_durable(t)` is the only caller of the sinks | Failpoint between link and fsync, plus a side-effect log check |
| I8 | No bit depends on physical inputs | Bits crate lints; physical values never cross into bits except threads and kernel id | G1 matrix; kernel/thread sweeps |
| I9 | MXCSR is default whenever bits code runs | Assert at process start and per task | Negative control: set FTZ in a worker, expect the abort |
| I10 | Workers never write `objects/` or `commits/` | The worker gets a `ScratchStore` type without those methods | Type check; failpoint review |

## 4. Interfaces

### 4.1 CLI (final now)

| Command | Semantics | Exit codes |
|---|---|---|
| `theseus gen-data <out> --records N --seed S` | Deterministic synthetic dataset for the slice | 0, 1 |
| `theseus init <run> --config cfg.json --data <file>` | Validates config (L ∣ B, N < 2²⁴, shapes), builds S₀ (deterministic init from seed; S₀ is an input whose hash goes in R), publishes the S₀ object, genesis and C₀. Idempotent: a re-run with identical config succeeds; a different config fails at the genesis publish | 0; 2 when genesis exists and differs |
| `theseus run <run> --config cfg.json --data <file> [--workers N] [--kernel scalar\|avx2] [--threads n] [--no-lock-unsafe]` | Recover, then train to T | 0 done; 2 refused (lock, R mismatch); 3 non-finite halt; 4 determinism alarm; 5 store integrity; 1 other |
| `theseus worker` | Internal. Speaks the pipe protocol on stdin/stdout | - |
| `theseus status <run>` | Protocol read: head, run_id, last loss | 0, 5 |
| `theseus trace <run> --data <file> --t T --shard s --kernel k --threads n [--dump <file>]` | Re-executes one shard and prints the SHA-256 of every op output in program order; `--dump` writes the grad (little-endian f32) | 0, 5 |

`--no-lock-unsafe` exists only in builds with `--features inject` and also disables GC. It is used by the two-coordinator test.

### 4.2 Coordinator ↔ worker protocol (final now: messages are hints)

Newline-delimited canonical JSON, at most 4 KiB per line, over the child's stdin and stdout. Worker stderr goes to `log/`.

| Direction | Message | Meaning |
|---|---|---|
| W→C | `{"hello":{"pid":…, "kernel":"avx2", "threads":2, "spec":"theseus-spec/1", "build":"<git sha>"}}` | Sent once. A spec mismatch makes the coordinator kill the worker |
| C→W | `{"task":<u64>,"commit":"<h_t>","t":<t>,"shards":[…]}` | Compute these shards for this commit |
| W→C | `{"task":<id>,"s":<s>,"ok":true}` | Published `scratch/<h_t>/<s>.grad` |
| W→C | `{"task":<id>,"s":<s>,"ok":false,"err":"<code>"}` | `pruned` (state gone), `io`, `integrity`, `nonfinite` |
| C→W | EOF on stdin | Exit after the current shard |

**Semantics.** Any message may be lost, duplicated, delayed or reordered without affecting safety. The coordinator:
- treats `done` as a prompt to `read_verified` the address;
- ignores `done` for any commit other than the current one;
- dedupes by s.

A worker processes tasks in arrival order and holds at most one S_t in cache.

No authentication: the pipes exist only between a parent and its own exec'd children (`FAILURE_MODEL.md` §5).

### 4.3 Liveness parameters (physical, can be tuned later)

| Parameter | Value |
|---|---|
| `shard_timeout` | max(1 s, 20 × the median shard time so far) |
| Action on timeout | Duplicate dispatch of the shard to the least-loaded other worker, preferring a different kernel variant (a free cross-kernel check through publish-once) |
| Worker death | Pipe EOF, then `waitpid`, respawn up to the target W, re-dispatch its pending shards |
| Spawn failure | Exponential backoff to 5 s; with 0 workers for 60 s, exit 1 |

### 4.4 Store API (internal; final now)

```
publish(tmp: TmpFile, final: Name) -> Result<Published | Identical, StoreError>   // link + EEXIST compare
read_verified(name: Name, expect: Sha256) -> Result<Bytes, StoreError::{Missing, Corrupt}>
scan(&self) -> Result<Vec<(t, Bytes)>>                // fsync(commits/) then list + read
commit(&RunLock, manifest: CommitRecord, state: StateBlob) -> Result<Durable(t)>   // I1 order
gc(&RunLock, keep: &Retention)
```

`ScratchStore` (worker) has only `read_verified`, `scan_one(t)` and `publish_grad`.

### 4.5 Retention and GC (physical)

- Keep the state objects of the last 4 commits and of every 50th commit. Keep every commit record forever; each is about 1–10 KB.
- Delete scratch directories for every commit except the head.
- GC runs only under the lock, after `durable(t)`, and never touches a name referenced by a commit ≥ head − 3.
- A reader that finds an object pruned gets `Missing`, never wrong bytes (N16).

## 5. Core design decisions

| # | Decision | Why | Trade-off | Alternative rejected | Evidence or assumption |
|---|---|---|---|---|---|
| D1 | **Commit = `link(2)` of a fsynced manifest into `commits/<t>`**, publish-once everywhere | One atomic, no-overwrite, kernel-provided CAS. Inspectable with `ls`/`jq`/`sha256sum`. std-only (`std::fs::hard_link`) | Single host. Directory fsync semantics are an assumption under power loss | `rename` (overwrites: 0 of 200 single winners); `renameat2(RENAME_NOREPLACE)` (equivalent, untested here, needs libc); SQLite (sound, but adds a C dependency and hides the protocol, which is the thing under study; kept as the fallback if M4 finds link-protocol defects) | [Verified F3 H1, H4] |
| D2 | **Pure bits crate separated from plumbing** | Makes "no physical value reaches a bit" a lint, not a review habit | Two crates; threads and kernel id must be passed in explicitly | One crate with conventions | M1 showed how easily stock libraries leak order |
| D3 | **Single coordinator + stateless exec'd workers, step barrier** | Simplest topology that exercises every promise; workers hold nothing durable, so killing them is always safe | The coordinator does reduce + AdamW (fine at this scale; §9) | Leaderless workers that race to commit (elegant under determinism, but claims and liveness get complex); ZeRO-sharded optimizer owners (multi-writer commit adds no new promise in V1); SPMD ring all-reduce (float ring breaks G1: E1) | E3; research §13.1 |
| D4 | **Gradients exchanged through the store (scratch), not over pipes** | Grads survive a coordinator crash and are reused; duplicates are deduped by address and checked by byte compare; the reducer has one input path | Write and read of L × P floats per step (tmpfs or page cache; ~160 MB per step for a 5M-param GPT) | Gradient payloads over pipes (faster, but loses reuse, dedupe and inspectability) | [Assumed] I/O cost is small against GPT step time; measure in M5 |
| D5 | **Fencing by address `(commit_hash, s)`; no generation numbers** | A stale gradient cannot be named by a current reader. Nothing to persist or increment | Every step's scratch is in a new directory | Generation counters (E3) need durable increments and a check at every reader | Analytic; tested in M3 (zombie) |
| D6 | **Exclusive flock on genesis.json; link CAS is the safety net; GC is the only lock-dependent operation** | Kernel-managed, released on SIGKILL [Verified A1]; no clocks | A SIGSTOPped coordinator blocks progress until killed | Time-based leases (need bounded pauses for safety and add clocks); a separate lock file (deletable, AR-9); consensus (out of scope, single host) | [Verified A1 probe] |
| D7 | **Commit every step** | Recovery is trivial; replay is at most one in-flight step; per-step localization needs no bisection | Each step pays about 4 fsyncs (~2–5 ms); it dominates for the tiny net and is ~0.5% for GPT | Commit every k steps (more replay; manifests need per-step digests; k stays a future option because G1 makes cadence physical) | [Verified E5: 2.03 ms per manifest; 903 MB/s] |
| D8 | **One packed state object per commit**, with per-tensor hashes in the manifest | 1 data fsync instead of ~100; per-tensor localization is kept | No cross-commit dedupe (dense Adam changes 100% anyway) | One object per tensor (fsync count); deltas (nothing to save: E1 H4) | [Verified E1: ≥ 99.99% of elements change per step] |
| D9 | **Fixed PAIR tree over L shards** | Pure f32, one rule shared with SUM8, simplest to specify and check | All L grads must be present; memory is L × P in the reducer (streaming PAIR is possible later) | Fixed-point exact sum (E6: order-free, more accurate, but needs a max pre-pass and per-block grids, so it is a bigger spec); ring | [Verified F2, E1] |
| D10 | **Manifest = logical values only; provenance in `log/`** | Makes the commit bytes the oracle (G1) and gives the online byte-compare its meaning | Provenance is not in the hash chain (it is untrusted diagnostics) | Recording W/kernel in the manifest (breaks byte equality) | Analytic |
| D11 | **Floats as bit strings in JSON; canonical JSON** | Independent checkers parse without double rounding; canonicity is checkable | Less human-readable (status prints the decimal) | Decimal JSON floats | Analytic (Python decimal → f64 → f32 double rounding) |
| D12 | **Python independent checker, f64 oracle and harness** | Independence from runtime code: a different language and different parsing. The harness sits outside the system | Two implementations of the plan and formats to maintain (small) | Rust checker sharing crates (not independent) | Research §8 item 9 |
| D13 | **Failpoints compiled into the shipped binary (`THESEUS_FP=role:n`); bug injections only behind `--features inject`** | Tests exercise the real binary; negative controls cannot leak into a normal build | An env var can crash a production process (documented) | Failpoint crate (dependency for ~20 lines) | F3 used the same mechanism |
| D14 | **Philox-4x32-10 + Feistel permutation for data order** | Standard, has known-answer vectors, integer only, easy to reimplement in Python | Feistel cycle-walking costs up to ~4 rounds per sample | SHA-256-based rounds (slower, no known-answer tests); stored shuffles (state to persist) | Random123 KATs [Doc] |
| D15 | **Binary built for x86-64-v3; scalar kernel uses hardware fma** | Removes the libm `fmaf` path (slow, M2 note); both kernels exist on every target machine | Excludes pre-Haswell CPUs (N2) | Runtime dispatch with a software fma fallback | [Verified M2 asm note] |

## 6. Reuse versus redesign

| Item | Class | Justification |
|---|---|---|
| M2 GEMM/SUM kernels | **EXTEND** into theseus-bits | Sound and verified. Needs the NT/TN layouts, edge sweeps, and later packing |
| F1 exp/log | **KEEP** (port verbatim; normative constants) | Exhaustively verified |
| F3 publish/link protocol | **EXTEND** | Add the reader fsync rule, publish-once byte compare, links for objects and grads, the flock |
| E3 checker ideas (localization by shard/tensor) | **REDESIGN** as `tools/check.py` over the real on-disk format | E3 shares `F` and simulates storage |
| E3 generation fencing | **REMOVE** | Replaced by address fencing (D5) |
| Merge-study "W ∣ L" | **REMOVE** | F2 disproves the need |
| Research B2 "snapshot every N + replay" | **REMOVE** | D7 |
| ZeRO-sharded optimizer owners, ring all-reduce, curriculum planner | **REMOVE from V1** | No V1 promise needs them; revisit with the conditions in §9 |
| E6 fixed-point reduction | **KEEP as an alternative** (not built) | D9 trade-off |
| `research/SPEC_PROMISES.md` | **KEEP as history**; superseded by `SPEC.md` | - |

**Behaviour preserved:** every verified property in §1.
**Behaviour intentionally changed:** guarantee wording (SPEC §9), the lock target, and the gradient key.

## 7. Minimal end-to-end vertical slice

**Purpose:** validate the architecture (store, protocol, processes, oracles, harness) before the GPT engine exists. Each piece is real except the model size.

| Aspect | Slice choice | Why |
|---|---|---|
| Model | MLP 32 → 64 → 8, tanh, softmax-CE, 2,632 params | Exercises GEMM NN/NT/TN, CHAIN, SUM8, exp, log, tanh, PAIR, clip, AdamW, which is every primitive class GPT needs except embedding scatter and attention |
| Data | `gen-data`: 4,000 records of 32 f32 + 1 u32 label, from a fixed teacher. 4,000 is not a multiple of B = 64, so the batch at t = 62 straddles epochs 0 and 1 | Deterministic, hashable, no tokenizer; exercises the epoch edge |
| R | B = 64, L = 8 (8 samples per shard), T = 300 steps (4.8 epochs), AdamW with lr 1e-2, warmup 20, linear decay, clip 1.0, wd 0.01 | Small enough that one run takes seconds |
| Processes | Real coordinator plus W exec'd workers over pipes | The real topology |
| Store | The real format on ext4 | The real protocol |
| Oracles | Golden hash; `check.py`; `oracle_f64.py` | All three oracle kinds |
| Faults | Enumerated failpoints for each role; random kill -9; SIGSTOP zombie; message fuzz; two coordinators; W schedule 4 → 2 → 8 → 3; kernel switch | Each fault class except F-power |
| Negative controls | `TESTING.md` §6, all detected | Proves the tests can fail |

**Not in the slice:**
- embedding, attention, RMSNorm;
- packing for performance;
- F-power;
- dual execution.

Exit criterion: `PLAN.md` gate after M3.

## 8. Adversarial review

Method: for each guarantee, I tried to construct an execution that violates it under the fault model, and for each component I asked what an attacker who controls scheduling, crashes and message delivery could do. The "Result" column records the change made to the design.

| # | Attack or question | Finding | Result |
|---|---|---|---|
| AR-1 | Can physical data reach a commit and break byte equality? | The v0 sketch put W and assignments in the manifest | D10: manifest is logical only; provenance goes to `log/` |
| AR-2 | Can anyone act on a linked-but-not-durable commit that then vanishes on power loss? | Yes in v0: an evaluator could read a just-linked commit | Reader fsync rule (SPEC §3.2). Side effects only after durable (I7). Recovery re-emits head side effects |
| AR-3 | Concurrent coordinators plus GC | Without the lock, new coordinator B (head t) GCs the uncommitted object for S_{t+1} that stale A just fsynced. A then links `commits/<t+1>`, which now references a missing object. If B crashes before it rewrites the same object, the store holds a committed record with no state | GC requires the lock (I6). Lock-bypass tests run with GC disabled. v0's "split-brain harmless" was false as stated |
| AR-4 | Can a worker corrupt state while obeying the protocol? | Yes: wrong bytes published first under the correct address are adopted (value fault) | Scope of G5 narrowed; N8; detection via oracles; dual execution is optional M6 |
| AR-5 | Pre-crash scratch reuse imports a torn grad (power loss, no fsync) | Possible on ext4 without fsync | Header payload hash checked on every read (I3); reject, delete, recompute |
| AR-6 | `EEXIST` on a content-addressed object hides a corrupt pre-existing file | Possible after bit rot | Publish-once always compares bytes on EEXIST |
| AR-7 | Order bug invisible at the W values tested | F2: order_bug matched exactly at W = 8 | Test matrix W ∈ {1, 2, 3, 4, 5, 8}, including a prime, non-divisors and W = L |
| AR-8 | Workers inherit the coordinator's lock and keep it alive after its death | Would block recovery | [Verified A1]: std opens with O_CLOEXEC, and the lock is released while the exec'd child lives |
| AR-9 | Delete and re-create the lock file, so two coordinators each hold "the" lock | Real with a separate `run.lock` | Lock genesis.json, which is immutable and never deleted while the run exists |
| AR-10 | A SIGSTOPped coordinator holds the lock forever | Liveness loss | Accepted and documented (SPEC §2.1). Leases were rejected because they make safety depend on clocks; here safety does not depend on the lock at all |
| AR-11 | Double rounding in the independent checker | Decimal hyperparameters would make Python disagree with Rust on rare values | Floats as bit strings (D11) |
| AR-12 | The golden run itself is flaky (uninitialized memory, a hash-order leak) | The oracle would be meaningless | Acceptance: 3 golden runs must agree, and the bits crate bans HashMap |
| AR-13 | Coordinator memory and recovery scan grow without bound | L × P reducer buffers; O(n) recovery | Bounds stated in §9 with triggers |
| AR-14 | Rust `hard_link` might not be plain link(2) EEXIST semantics | The F3 evidence is from Python | M2 acceptance re-runs the H1 race in Rust |
| AR-15 | The dataset file is modified in place after the startup hash check | Silent G2 violation | [Assumed A-D1] the dataset is immutable. `init` and the workers hash it at start, the harness makes it read-only, and the checker re-hashes it |
| AR-16 | Coordinator-side kernel choice (reduce/AdamW) is also physical | Was untested in the v0 plan | Test matrix switches the coordinator's kernel too |
| AR-17 | The AVX2 elementwise AdamW uses fma where the spec has mul+add, or the reverse | A classic SIMD divergence | AdamW ops are spelled exactly in SPEC §4; `*_ref` differential tests |
| AR-18 | A late `done` from the previous step is counted for the current one | Double count | Messages carry the commit hash; the coordinator dedupes by s and reads only the address `(h_t, s)` (I5) |
| AR-19 | A crash during recovery's GC leaves a half-deleted scratch or tmp | Only deletion of non-authoritative files; repeated next time | Recovery is idempotent |
| AR-20 | Does commit every step make the tiny-net chaos tests too slow? | About 2–5 ms per commit × 300 steps ≈ 1–2 s per run | Acceptable: 1,000-run campaigns take about 1 hour |

Residual risks that the review could not close:
- **A-FS1** directory-fsync semantics under power loss. This is still unverified on real ext4 and hardware: M4 checked the protocol assuming it. LazyFS does not model lost directory entries (`TESTING.md` §5).
- **Single host.** flock and link do not extend to multiple hosts. A multi-host V2 replaces only `store::{publish, lock}`, for example with an object store's conditional put.
- **Value faults** are detected offline, not contained (N8).

## 9. Scaling limits and triggers (build nothing for them now)

| Limit | V1 bound | Trigger to change | Change |
|---|---|---|---|
| Reducer memory L × P × 4 B | 8 × 5M × 4 B = 160 MB | > 25% of RAM | Streaming PAIR: reduce adjacent pairs as they arrive, O(P log L) |
| Recovery scan O(n) commits | ~10⁵ steps in seconds [Assumed] | Recovery > 10 s | A physical "verified prefix" cache, re-derivable |
| One coordinator does reduce + AdamW | O(L·P) per step | > 10% of step time | Shard AdamW across workers: multi-writer state objects, same commit point |
| Single host | - | Need more than 14 threads | V2 store over conditional-put object storage; the protocol is unchanged |
| Commit fsync cost | ~0.5% of a GPT step | > 5% | Commit every k steps (G1 makes cadence physical) |
