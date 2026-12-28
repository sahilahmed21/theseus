# Theseus testing strategy v1 (proposed)

Date: 2026-12-25. Every guarantee in `SPEC.md` has a test that can fail, and every test has a negative control that proves it can fail. A test without a detected negative control does not count as evidence.

## 1. Oracles

| Oracle | Question it answers | Independent of | Blind to |
|---|---|---|---|
| **O1 Golden hash** | Is this execution's history a prefix of H_R (G1)? | Everything physical | Bugs inside F_R, since golden shares them |
| **O2 Checker** (`tools/check.py`) | Is the store well-formed? Checks the chain, t sequence, canonical JSON, object hashes, `D_R(t)` (recomputed in Python) and run identity (G2, G3, G4, G9) | Runtime code: a different language, its own parser, its own Philox/Feistel | Numeric correctness |
| **O3 Math oracle** (`tools/oracle_f64.py`) | Does `S_{t+1}` equal an f64 recomputation from S_t within tolerance? Does the f64 backward match finite differences? | The Rust kernels and the backward code | Order and commit bugs (it never runs distributed) |
| **O4 Kernel conformance** | Does each kernel variant equal `*_ref` bitwise, and does `*_ref` equal the SPEC constants? | Physical choices | A spec that is itself wrong (O3 covers that) |
| **O5 Online publish compare** | Did two executions of the same address produce the same bytes? | - | Work done only once |

Tolerance for O3:
- `|a − b| ≤ 1e-5 + 1e-4·|b|` per element of θ after one step from an identical S_t;
- `≤ 1e-6` relative for the gradcheck in f64.

These tolerances are [Assumed]. M2 calibrates them on the golden run and records the observed maxima; the final tolerance is 10× the observed maximum.

GPT ops (`tools/oracle_gpt.py`, M5a): per output tensor `max|a − b| / max|b| ≤ 1.4e-5`, 10× the observed 1.35e-6 over 20 cases (every op, one block, two 2-layer GPTs). It is relative to the tensor's largest element because per-op gradients differ in scale by orders of magnitude. The causal-mask control misses it by 6e-1 or more.

## 2. Test layers

| Layer | Contents | Runs in |
|---|---|---|
| L-bits | Differential tests `*_ref ≡ scalar ≡ AVX2` over:<br>• sizes 1..80 for every dimension;<br>• the 11 M2 shapes;<br>• threads {1, 2, 3, 4, 8};<br>• all three GEMM layouts (NN, NT, TN).<br>Also:<br>• SUM8 at lengths {0, 1, 7, 8, 9, 4095, 4096, 4097, 3·4096+5};<br>• PAIR at lengths 1..17;<br>• F1 exhaustive exp/log (2 min);<br>• Philox KATs;<br>• Feistel bijectivity for N ∈ {1, 2, 3, 4095, 4096, 4097}. | `cargo test` (F1 exhaustive behind `--ignored`) |
| L-step | Golden run 3× (must agree); O3 on steps {0, 1, 62, 63, 299}; loss decreases (final mean loss ≤ 0.5× the step-0 loss) | `tools/` scripts |
| L-store | Rust publish race: 8 processes × 200 rounds give exactly 1 `Published` per round and the rest `Identical` (re-verifies F3 H1 for `std::fs::hard_link`). Also: canonical JSON round-trip; corrupt-byte injection on every file kind (I3); name validation fuzz | `cargo test` + script |
| L-matrix | G1 physical matrix (§3) | `tools/chaos.py matrix` |
| L-fault | Enumerated failpoints, random kill, zombie, message fuzz, two coordinators, ENOSPC (§4) | `tools/chaos.py` |
| L-power | F-power (§5, M4) | LazyFS or enumerator |
| L-checker | Checker self-test on mutated stores (§7) | `tools/check.py --selftest` |

## 3. G1 physical matrix

Every cell must produce `head hash = golden`. 3 golden repeats must agree first.

| Axis | Values |
|---|---|
| W (fixed for the run) | 1, 2, 3, 4, 5, 8, 12 (12 > L, so 4 workers idle) |
| Kernel per worker | all scalar · all AVX2 · alternating |
| Threads per worker | 1, 2, 4 |
| Coordinator kernel (reduce, AdamW) | scalar · AVX2 |
| W schedule (via control.json) | 4 → 2 → 8 → 3 at steps 50, 120, 200 |
| Kernel switch mid-run | all workers switch scalar → AVX2 at step 150 |

Total: a reduced factorial of 7 W × 3 kernel mixes × 3 thread counts = 63 runs, plus the 2 schedule runs × 2 coordinator kernels. At roughly 2 s per run this takes about 3 minutes.

## 4. Fault tests (F-crash, F-pause, F-msg, F-io)

### 4.1 Enumerated failpoints (exhaustive within chosen steps)

For each role (init, coordinator recovery, coordinator step, worker):
1. Count mode: run golden with `THESEUS_FP_COUNT=1`, which records the failpoint hit list per process.
2. For every hit index k that falls in steps {0, 1, 62, 63, T−1}, in recovery, or in init: start a run with `THESEUS_FP=<role>:<k>`.
3. After the SIGKILL, restart with no failpoint and run to T.
4. Assert: head hash = golden; checker passes; every committed prefix observed before the restart was a prefix of golden.

Recovery is also crashed at each of its own failpoints after a step crash, which makes double crashes.

Acceptance: 100% of points pass. Coverage report: every failpoint name in `FAILURE_MODEL.md` §2 was hit at least once.

### 4.2 Random kill campaign

- Each run gets 1–5 events at uniformly random times, each event drawn from:
  - SIGKILL a random worker (40%);
  - SIGKILL the coordinator (30%);
  - SIGKILL everything (10%);
  - SIGSTOP a worker for 0.1–3 s then SIGCONT (20%).
- In half the runs, apply the W schedule and the kernel switch as well.
- N = 300 runs for the slice and N = 1,000 at M6.
- Acceptance:
  - 100% golden.
  - The log shows at least 10% of coordinator kills landed between `commit.state_written` and `commit.commits_fsync`. Otherwise the campaign failed to probe the window, and the timing distribution must be fixed.
  - Statistics: 0 failures in 1,000 runs bounds the per-run failure probability below 0.3% at 95% confidence (rule of three). That is the claim; nothing stronger.

### 4.3 Targeted scenarios

| Scenario | Setup | Pass criterion |
|---|---|---|
| Zombie worker | SIGSTOP a worker mid-shard; kill and restart the coordinator; SIGCONT the zombie 3 steps later | Golden; the zombie's late publish lands under an old address and is never read (log shows its pid and path) |
| Message fuzz (inject build) | The worker drops 20%, duplicates 20% and delays 20% of `done` messages by 0–2 s; it also sends 5% `done` for a random wrong s | Golden; no deadlock; step-time inflation is reported |
| Two coordinators (inject build, `--no-lock-unsafe`, GC off) | Start A and B concurrently on one run | Golden; `publish_identical` > 0 in both logs; no exit 4 |
| Lock exclusivity | Start B while A is running | B exits 2 within 1 s |
| Paused lock holder | SIGSTOP A, start B | B exits 2; after SIGKILL of A, B starts and finishes golden |
| ENOSPC | Run directory on a 64 MiB loop-mounted ext4 (needs sudo, via `request_secret`), or with `RLIMIT_FSIZE` | Exit 1 with no commit corruption; after space is freed, resume gives golden |
| Config change on resume | Resume with each of B, L, lr, T, seed, dataset changed | Exit 2 each time |
| Corrupt file | Flip one byte in: a scratch grad (expect recompute), the head state object (expect exit 5), a commit record (expect exit 5) | As stated |
| FTZ | Inject build: a worker sets the FTZ bit | Worker aborts (I9); run recovers to golden |

### 4.4 Syscall-order test (I1)

- Run one step under `strace -f -e trace=openat,write,fsync,fdatasync,link,linkat,rename,renameat2,unlink`.
- Assert the exact order for each commit: object write*, fsync(object), link(object), fsync(objects/), manifest write, fsync(manifest), link(commit), unlink(tmp), fsync(commits/).
- This turns the protocol order into a checked artifact, independent of crash luck.

## 5. Power loss (F-power), M4

**LazyFS does not qualify** (read at commit `3edad01`): `lfs_link` and `lfs_rename` call `link(2)` and `rename(2)` on the backing directory at once, there is no `fsyncdir` handler, and `clear-cache` drops only cached file data. So an unsynced directory entry cannot vanish. It was not built either (no libfuse3 headers).

The tool is therefore `tools/power.py`, an ALICE-style enumerator:

- It traces `init` and `run` with strace, and requires that replaying the trace reproduces the real directory.
- Model (weaker than ext4 ordered mode): an unsynced file tail may be kept, lost, halved or zeroed; each directory entry holds its durable value or any later one until that directory is fsynced.
- Not modelled: reordering inside one tail, torn sectors, inode metadata, a second power cut during recovery, ext4 specifics. Workers' stderr logs are left out.
- Durable names, `log/`, and every file they reach are enumerated exhaustively at each cut. Files under `tmp/` and `scratch/` are sampled (all lost, kept, zeroed, halved, four random).
- Every distinct state is checked, recovered and compared with golden, then checked with `check.py`.
- Self-test: an unsynced link must be able to vanish, and a synced one must not.
- Acceptance: 0 violations on v1 for steps {0, 1, 62}; NC-12, NC-13 and NC-16 are detected.

It found one v1 bug: `init` never fsynced `scratch/`, so a power cut could lose `scratch/tmp` and every later `run` failed.

## 6. Negative controls (all behind `--features inject`; each must be detected)

| ID | Injected bug | Expected detector | Expected class | Notes |
|---|---|---|---|---|
| NC-1 | In-place commit: manifest written to its final name, then the state written | §4.1 enumerated crash → checker: torn or missing object | commit | F3 analog: 19 of 20 points |
| NC-2 | `rename` instead of `link` for commits, two coordinators, one with NC-6 active | With link: exit 4 online. With rename: silent; only the O1 offline diff catches it, at a shard grad | unclassified from the store alone; order with grad replay | Shows why publish-once compares |
| NC-3 | Grad address `(t, s)` instead of `(h_t, s)`, and two runs with different seeds share one scratch directory | O1 + checker grad mismatch | unclassified without replay (grad not retained); provenance with replay (replay reproduces golden, so the committed grad is not this step's computation) | Under G1, `(t, s)` is unique within one run, so fencing by commit hash is defense in depth against shared-scratch misconfiguration and determinism failures |
| NC-4 | Per-worker mean: each worker normalizes by its own tokens; the reducer averages workers | O1 at W ≥ 2 | semantic (δ ≥ 1e-3) | F2 `mean_bug` |
| NC-5 | Worker-order reduction: each worker pre-sums its shards; the reducer sums workers sequentially | O1 at W ∈ {2, 3, 4, 5} | order (δ ≤ 1e-5) | F2 `order_bug`; may hide at some W, which is why the matrix has many W |
| NC-6 | Split-K GEMM when threads > 1 | L-bits differential + O1 thread axis | order | M2 negative control |
| NC-7 | `f32::exp` (libm) in softmax | O4 conformance (exp vs `exp_ref` on 2³²) and the clippy ban (build fails without `allow`) | - | **O1 cannot see this on one machine**, because golden uses the same libm. It needs a cross-libm run (musl target, optional) |
| NC-8 | Physical cursor: on resume, data position = Σ shards done by the current workers × (B/L) / W | Checker G2: samples hash mismatch after a W change plus crash | data | E10-B class |
| NC-9 | β-powers reset on recovery (p₁ = p₂ = 1) | O1: first divergence at the first step after a restart | commit/recovery | Seen only in crash runs |
| NC-10 | Dedupe by message: the reducer adds a grad for every `done` received | Message fuzz (duplicates) → O1 | semantic | G4 |
| NC-11 | G9 check disabled; resume with B changed | Checker: `run` field changes mid-chain and the samples mismatch | identity | E10-B / OLMo-core#929 class |
| NC-12 | Side effect emitted between `commit.link` and `commit.commits_fsync` | F-power test: the side-effect log names a t that is absent after the crash | commit | M4 |
| NC-13 | Skip `fsync(objects/)` or the manifest fsync | F-power test → recovery: committed manifest with a missing or empty object | commit | M4 |
| NC-14 | FTZ set in a worker with the I9 assert disabled | O1 only if subnormals occur; the assert is the real detector | - | Documents why I9 exists |
| NC-15 | Shard split into 2 microbatches when threads > 1 | O1 thread axis | order | E7: 68% of elements |
| NC-16 | Reader without the fsync rule (status reads before fsync) | F-power test: reader saw t, which is absent after the crash | commit | M4 |

Acceptance for every milestone that lists an NC:
- 100% of its listed NCs are detected by the designated detector.
- NC-4, NC-5, NC-8, NC-9 and NC-10 are classified as the table says.
- The positive (bug-free) build passes the same test.

## 7. Checker self-test (the checker must also be able to fail)

Mutations applied to a copy of a good store, each needing the stated diagnosis:

| Mutation | Required diagnosis |
|---|---|
| Delete commit k | gap at k |
| Swap two commits | parent chain broken at the first |
| Flip a byte in a state object | object hash mismatch, with the tensor name |
| Edit one shard's samples hash | G2 violation at (t, s) |
| Re-serialize one commit with spaces | non-canonical JSON |
| Change genesis seed | run_id mismatch at t = 0 |
| Append a commit t+1 whose parent is t−1 | chain broken |

### 7b. NC-7 across libms (measured 2026-12-29)

The musl build of the normal binary reproduces both golden heads. The `inject-libm-exp` builds miss golden under glibc and under musl, but give the same heads as each other, so musl does not work as a cross-libm detector on this CPU. Over all 2^32 inputs the two `exp` functions differ on exactly 2 (1 ulp each), and training never hit them. With glibc's FMA path disabled they agree everywhere. The evidence for banning libm is that either libm moves both heads away from `exp_ref`.

The test suite itself was not run under musl, only the two pinned heads.

## 8. Cost-of-exactness measurement (M5/M6, reported, not a gate)

- Same model and data, on the same machine:
  - canon kernels (scalar, AVX2) at 1 and 4 threads;
  - OpenBLAS via NumPy;
  - PyTorch CPU.
- Report step time, `commit_ms / step_ms`, and recovery time.
- Method: P-cores pinned (`taskset`), 5 repetitions, median and IQR.
- M2 already showed that benchmark noise on this laptop is large.
