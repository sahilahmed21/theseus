# Theseus SPEC v1 (draft for approval)

Status: **approved 2026-12-25** (OD-1: Python checker; OD-2: scratch in the run directory). Supersedes `research/SPEC_PROMISES.md` (contract draft v0). Section 9 lists what changed from v0 and why.

This document is the contract. Every architecture decision in `ARCHITECTURE.md` is judged against it. Where prose here and code disagree, the code is wrong until this document is amended.

Labels used throughout the design set:
- **[Verified]**: measured in this repository. The experiment and output file are named.
- **[Doc]**: from a primary source.
- **[Assumed]**: believed true and not yet tested here. Each one has a validation step in `PLAN.md`.
- **[Decision]**: chosen by this design. The alternatives are in `ARCHITECTURE.md` §5.

---

## 1. Definitions

- **Run identity R.** The canonical bytes of `genesis.json` (§6.2). It covers:
  - the spec version and the model config;
  - the optimizer hyperparameters, stored as f32 bit patterns;
  - the total step count T, the global batch B and the logical shard count L;
  - the seed;
  - the dataset hash and the hash of the initial state S₀;
  - an optional fork parent.

  `run_id = SHA-256(genesis bytes)`.
- **Logical state** `S_t = (θ, m, v, p₁, p₂)`. Here θ, m and v are every parameter tensor in canonical order, `p₁ = β₁ᵗ` and `p₂ = β₂ᵗ`. The step index t counts the optimizer steps applied.
- **Step function** `S_{t+1} = F_R(S_t, t)`. It is a pure function. Its only inputs are S_t, t and the bytes named by R.
- **Canonical history** `H_R = (C₀, C₁, …, C_T)`. These are the commit records that the golden execution produces (§7.1). Every Cₜ is a byte string (§6.3).
- **Physical execution.** Everything not in R:
  - the worker count and the shard-to-worker map;
  - thread counts and the kernel variant (scalar or AVX2);
  - process ids, timing and scheduling;
  - crashes, restarts, retries and duplicate execution;
  - the retention policy, the scratch location and file paths.
- **Committed.** Step t is committed iff the file `commits/<t>.json` exists (§3.4, §6.1).
- **Durable.** Commit t is durable once `fsync` on the `commits/` directory has returned after its link was created, by any process.
- **Protocol reader.** Any component that reads commits through the store API: recovery, workers, the checker, status, export. A protocol reader calls `fsync(commits/)` before it lists the directory. **So a protocol reader only ever observes durable commits** (§3.2).
- **Platform class P (V1).**
  - x86-64 Linux, a local journaling filesystem (ext4 is tested), and a binary built for `x86-64-v3` (AVX2 + FMA).
  - MXCSR equal to `0x1F80` in its control bits: round to nearest, all exceptions masked, no FTZ, no DAZ.
  - Rust 1.99.1 at the time of writing. RFC 3514 float semantics: no contraction or reassociation, and NaN payloads are unspecified.

## 2. Guarantees (final wording, v1)

Each guarantee states its fault scope, how it is checked, and its evidence status. The fault classes are defined in `FAILURE_MODEL.md` §1:
- **F-crash**: crash-stop of any process at any instruction;
- **F-pause**: a process is stopped and resumed at any later time;
- **F-msg**: messages are lost, duplicated, delayed or reordered;
- **F-io**: ENOSPC, EIO and short writes;
- **F-power**: a power cut that loses data that was not fsynced.

| ID | Guarantee | Fault scope | Checked by | Status |
|---|---|---|---|---|
| **G1 Prefix determinism** | For a fixed R on P, the committed history of **every** physical execution is a prefix of H_R, **byte for byte**. A run may stop early (crash, halt, disk full), but it never diverges. In particular `SHA-256(C_T)` is the same for every execution that completes. | F-crash, F-pause, F-msg, F-io; F-power for durable commits | Golden-hash oracle: the head manifest hash, plus a per-step manifest diff | Kernels [Verified M2, F1]. Full step: M2/M3 |
| **G2 Logical data consumption** | Step t consumes exactly the sample sequence `D_R(t)` defined in §5: a pure function of (R, t), cut into L fixed shards with a fixed order inside each shard. Over the infinite stream, every sample appears exactly once per epoch, and batches may straddle epochs. The worker count, failures, restarts and retries never change `D_R(t)`. | all | The independent checker recomputes `D_R(t)` in Python and compares it with each manifest's per-shard `samples` hash | Design. M2 checker |
| **G3 Atomic visibility** | A protocol reader observes either all of commit t (manifest plus a state that is reproducible bit for bit from the newest snapshot at or below it) or none of it. No byte of step t's state is reachable through `commits/` before the link. | F-crash, F-pause, F-io; F-power [Assumed] | Enumerated crash points per role (`TESTING.md` §4); the checker verifies every hash | Process crash [Verified F3: 0 of 26]. Runtime: M2/M3 |
| **G4 Exactly-once state transition** | The committed history holds each t in 0..head exactly once, with no gaps and with parent hashes chained. Each commit applies exactly one optimizer update built from exactly one gradient contribution per logical shard s ∈ [0, L). Retried, duplicated or speculative shard work cannot change Cₜ₊₁. **External side effects** (metrics, exports) are **at-least-once**, keyed by t, and emitted only after t is durable. | all | Checker: chain and t sequence. Duplicate and late-message injection. Dedupe negative control | Commit race [Verified F3 H1: 200 of 200] |
| **G5 Fault containment** | A process that crashes, pauses, restarts, becomes a zombie or runs alongside a stale duplicate can only delay commits. It cannot change any committed byte. This holds for any number of stale workers. For coordinators, the run lock makes a second live coordinator impossible on P. If the lock is bypassed, the link CAS still guarantees a single winner, and the loser byte-compares (§3.4). **Value faults are out of scope for containment**: wrong bytes from a bug, an SDC or a malicious process. They are covered by G8 detection. | F-crash, F-pause, F-msg | Zombie (SIGSTOP/SIGCONT) injection, two-coordinator injection, protocol fuzzing, golden hash | E3 sim only. M3 |
| **G6 Complete recovery** | After any crash of any subset of processes, a restarted coordinator resumes from the highest commit. That commit is either durable already or made durable by recovery's `fsync`. Recovery does not truncate, roll back or rewrite any commit. The resumed run's weights, optimizer state (m, v, p₁, p₂), data position and RNG position equal those of the uninterrupted run at that t. Recovery is itself crash-safe: a crash during recovery is followed by a normal recovery. If a commit fails validation, recovery **fails closed** (it halts with a diagnosis) and never skips the commit. | F-crash, F-pause; F-power [Assumed] | Crash at every failpoint, including recovery's own, then run to T and compare the head hash with golden | F3 (state chain). M2/M3 |
| **G7 Durability** | A durable commit survives F-crash of every process. It also survives F-power on filesystems that honour `fsync` (N9). Nothing outside the store observes a commit before it is durable. | F-crash; F-power [Assumed] | kill -9 suites. F-power: LazyFS or a crash-state enumerator (`PLAN.md` M4) | F-crash [Verified F3]. F-power: unverified |
| **G8 Detectability and localization** | Any G1–G6 violation that the oracles observe is reported as: the first divergent step t; the divergent field (state tensor, shard samples, shard grad, optimizer scalars, chain); the shard s and tensor name; and, through trace replay, the first divergent op. It also carries a class (order, semantic, data, commit/recovery, value), with the confidence rule of §7.3. A byte mismatch at publish time (§3.4) is reported online and halts the run. | n/a | Every negative control in `TESTING.md` §6 must be detected and correctly classified | F2/F3 controls [Verified]. Runtime: M3 |
| **G9 Identity integrity** | `run` refuses (exit 2) when the configured R differs from the stored genesis R, when the binary's spec version differs, or when the store's format version is unknown. Any change to R is an explicit fork: a new run directory whose genesis names the parent `(run_id, t, commit hash)` and uses the parent's S_t as S₀. | n/a | Resume with a changed B, L, lr, T, seed or dataset must exit 2. Negative control with the check disabled must be caught by the checker | Design. M2 |

### 2.1 Liveness (stated, not guaranteed)

With the coordinator alive and holding the lock, at least one live worker, and the store writable, every step commits within a bounded time. The bound depends on the timeouts in `ARCHITECTURE.md` §4.3. Liveness is lost, and safety is kept, in these cases:
- a SIGSTOPped coordinator that holds the lock (an operator or the harness must kill it);
- zero workers;
- a full disk that GC cannot relieve;
- non-finite values, which cause a deterministic halt at the same t in every execution.

## 3. Resolved semantics

### 3.1 States of a step

`planned → computing (gradient objects in scratch) → reduced (in coordinator memory) → published (state object durable) → linked (commits/<t+1> exists) → durable (commits/ fsynced)`.

- Only *durable* is observable by protocol readers.
- *Linked but not durable* exists only between the writer's `link` and its directory `fsync`, or until a protocol reader's `fsync`.
- A step that has not been linked has no effect on any reader, whatever else exists on disk.

### 3.2 Visibility vs durability

- Writer order: data `fsync` of the object, then `fsync(objects/)`, then the manifest file `fsync`, then `link`, then `fsync(commits/)`, then side effects.
- Reader rule: `fsync(commits/)`, then list.
  - Under F-crash the two rules collapse visibility into durability: whatever a protocol reader sees cannot later disappear.
  - Under F-power, a link that no protocol reader has seen may vanish. Nobody acted on it, so nothing breaks. This depends on [Assumed A-FS1]: `fsync` on a directory fd by any process persists that directory's entries on ext4. M4 (`tools/power.py`) checks the protocol given this assumption; it cannot test ext4 or the disk.

### 3.3 Gradient identity

- A shard gradient is addressed by `(commit_hash(Cₜ), s)`. `commit_hash` already binds run_id, t, S_t and the step record, so there are no generation numbers.
- A gradient computed from any other state lives at a different address. No reader for step t can ever select it. This is the fencing mechanism.
- Its integrity is a SHA-256 of the payload, stored in the file header and checked on every read.

### 3.4 Publish-once

Every file under `objects/`, `commits/` and `scratch/`, and `genesis.json` itself, is created by `publish(tmp, final)`. The diagnostic log and `control.json` are physical and are not part of the store = `link(tmp, final)`, then `unlink(tmp)`. On `EEXIST` the publisher compares the existing bytes with its own:
- equal: success, because the work was done twice;
- different: **G1 alarm**. Log both hashes, keep both files (the losing tmp is renamed `final.conflict.<pid>`), and halt with exit 4.

This one primitive gives first-writer-wins (CAS) for commits and genesis, idempotent dedupe for objects and gradients, and an online determinism check for free.

### 3.5 Stale coordinator

- **Exclusivity.** The coordinator holds an exclusive `flock` on `genesis.json` for its whole life. If `try_lock` fails, it exits 2.
- **Why genesis.json and not a separate lock file:** a lock file can be deleted and re-created, and the new inode would let a second coordinator take a second lock. genesis.json is immutable and is never deleted while the run exists (`ARCHITECTURE.md` §8, AR-9).
- **Lock behaviour on this host [Verified A1 probe, Rust 1.99.1 `File::try_lock`]:**
  - a SIGSTOPped holder keeps the lock;
  - a SIGKILLed holder releases it, even while an exec'd child is alive, because fds are `O_CLOEXEC`.
- **Garbage collection** (deleting objects or scratch) is the only operation whose safety depends on the lock. Correctness of commits does not depend on it (§3.4).

## 4. Numeric specification (spec version `theseus-spec/1`)

Every value is f32, and every operation listed is one IEEE-754 binary32 operation with round-to-nearest-even.
- `fma(a,b,c)` is a single rounding.
- `a*b+c` written without `fma` is two roundings.

Normative reference implementations live in the bits crate (`*_ref`). Each optimized variant must match them bitwise.

| Primitive | Definition |
|---|---|
| **DOT chain** | `c = +0.0; for k in 0..K ascending: c = fma(a_k, b_k, c)`. Every GEMM output element, in every layout (NN, NT, TN), is exactly one DOT chain over its contraction index. Parallelism and SIMD only across output elements, never over k. Split-K is forbidden. [Verified M2: 380 of 380 variants] |
| **SUM8** (row reductions) | Blocks of 4096 elements. Inside a block, element i goes to lane i mod 8 (`lane += x`, in order). Lanes are combined by PAIR over 8. Block partials are combined by PAIR. [Verified M2] |
| **PAIR** (fixed tree over a list) | Repeat until one value remains: replace the list by adjacent pairs `(x₀+x₁, x₂+x₃, …)`. An odd last element carries up unchanged. Defined for any length ≥ 1, element-wise for tensors. |
| **CHAIN** (accumulation over samples) | `c = +0.0; for n ascending: c = c + x_n`. Used for bias gradients and per-shard loss sums. |
| **exp** | The F1 algorithm, normative constants [Verified F1, exhaustive over 2³²]:<br>• Clamp the input to [−87, 88]. NaN passes through.<br>• `t = fma(x, LOG2E, 12582912)`, `n = t − 12582912`.<br>• `r = fma(n, −LN2_LO, fma(n, −LN2_HI, x))`, with LN2_HI = `0x3f317200` and LN2_LO = `0x35bfbe8e`.<br>• Horner with fma over 1, 1, 1/2, 1/6, 1/24, 1/120, 1/720, 1/5040.<br>• Scale by 2ⁿ through exponent bits. |
| **log** | The F1 algorithm:<br>• NaN passes through. x < 0 gives `0x7fc00000`.<br>• Clamp to [MIN_POSITIVE, MAX].<br>• Reduce m to [√½, √2) with `0x3f3504f3`.<br>• `s = (m−1)/(m+1)`, `z = s·s`.<br>• Horner with fma over 1, 1/3, 1/5, 1/7, 1/9, then `p = (s+s)·p`.<br>• Result `fma(e, LN2_HI, fma(e, LN2_LO, p))`. |
| **tanh** | `1 − 2/(exp(x+x) + 1)`, four roundings plus exp. Backward: `dy · (1 − y·y)`, three roundings. |
| **softmax-CE (per sample)** | `μ = max_j z_j`, which does not depend on order.<br>`e_j = exp(z_j − μ)`, `σ = SUM8(e)`.<br>`loss = (μ + log σ) − z_y`.<br>`dz_j = e_j/σ − [j=y]`. This is **un-normalized**: there is no 1/N here. |
| **Shard gradient** | For shard s, with samples in `D_R(t)` order:<br>• dW is a DOT chain over the shard's samples.<br>• db is a CHAIN.<br>• loss_s is a CHAIN of per-sample losses.<br>A shard is never split (E7: splitting changes 68% of elements [Verified]). |
| **Reduce** | `G = PAIR(g₀, …, g_{L−1}) / f32(N)` element-wise, with `N = Σ tokens` from the plan, and N < 2²⁴ asserted. Only the reducer divides. [Verified F2: bitwise for W = 2, 3, 4 and 8] |
| **Clip** | `q_p = SUM8(g ⊙ g)` per tensor, where each square is rounded.<br>`Q = CHAIN over tensors in canonical order`, `‖G‖ = sqrt(Q)`.<br>If `‖G‖ > c`, then `κ = c / (‖G‖ + 1e-6)`, otherwise κ = 1. `G ← G·κ`, with the multiply skipped when κ = 1. |
| **LR schedule** | If t < warm: `lr_t = lr · (f32(t+1) / f32(warm))`.<br>Otherwise: `lr_t = lr · (f32(T−t) / f32(T−warm))`. |
| **AdamW** (per element) | `m' = fma(β₁, m, c₁·g)`, `v' = fma(β₂, v, c₂·(g·g))`, with c₁ = 1−β₁ and c₂ = 1−β₂ stored as bits in R.<br>`p₁' = p₁·β₁`, `p₂' = p₂·β₂` (stored in the commit; no `powi`).<br>`m̂ = m'/(1−p₁')`, `v̂ = v'/(1−p₂')`, `u = m̂/(sqrt(v̂)+ε)`.<br>`θ' = fma(−lr_t, fma(wd, θ, u), θ)`. |
| **Non-finite** | If any element of G, θ', m' or v', or any loss, is NaN or ±Inf, the coordinator halts with exit 3 before publishing. Every execution halts at the same t. |

Banned in the bits crate (enforced by `clippy::disallowed_methods` and `disallowed_types`, plus a CI grep):
- `f32/f64::{exp, ln, log*, powi, powf, sin, cos, tan, tanh, exp_m1, ln_1p, cbrt, hypot}`;
- approximate-reciprocal intrinsics (`_mm*_rcp*`, `_mm*_rsqrt*`);
- `HashMap` and `HashSet`, whose iteration order is randomized;
- `std::time`, `std::env` and `std::fs`;
- float atomics.

The MXCSR is asserted (`csr & 0xFFC0 == 0x1F80`) at process start and at the start of every task.

## 5. Data specification

- **Dataset.** One file of N fixed-size records. Its SHA-256 is in R; its path is physical. A sample is identified by its record index i ∈ [0, N).
- **Counter RNG.** Philox-4x32-10 (Random123). It must pass the Random123 known-answer vectors.
- **Epoch permutation.** `perm_e` is a 4-round balanced Feistel network over [0, 2^k), where k is the smallest even number with 2^k ≥ N. Round j uses `Philox(key = (seed_lo, seed_hi), ctr = (e, j, right_half, 0))[0]`, masked to k/2 bits. Cycle-walking: reapply until the value is < N.
- **Stream.** Global stream position p maps to sample `perm_{p div N}(p mod N)`.
- **Batch.** Step t takes positions `[t·B, (t+1)·B)`. Shard s takes the contiguous positions `[t·B + s·B/L, t·B + (s+1)·B/L)`, in ascending order. L must divide B (validated at `init`).
- **Token count.** `N_R(t) = B · tokens_per_sample`. The slice has 1 token per sample; the GPT configuration has T_ctx per sample.
- **Sample hash.** The per-shard `samples` field is SHA-256 over the shard's record indices, each as u64 little-endian, in order.

### 5.1 Clarifications adopted at M1 (normative; confirmed 2026-12-25)

These fill gaps that §4–§5 left open. Golden hashes depend on every one of them.

1. **Canonical tensor order (MLP):** `w1, b1, w2, b2`.
2. **Weight layout:** row-major, `[d_in, d_out]` (in × out).
3. **Bias add:** a single add after the DOT chain (`y = dot + b`).
4. **S₀:**
   - weights uniform in ±1/√fan_in, drawn from Philox with counter word 3 = 1, so the stream is disjoint from the Feistel rounds;
   - zero biases;
   - m = v = 0 and p₁ = p₂ = 1.

   S₀ is still an input: its hash is in R.
5. **Feistel halves:**
   - left = high k/2 bits;
   - round `(L, R) → (R, L ⊕ F(R))`;
   - output `L << (k/2) | R`.
6. **Epoch counter:** the epoch counter word is u32. `plan` refuses an epoch ≥ 2³².
7. **max:** μ starts at z₀ and is replaced only on strict `>`. For ±0 the result depends on order; it is deterministic because the scan is fixed and ascending.
8. **Empty sums:** SUM8 of length 0 is +0.0. PAIR requires length ≥ 1.
9. **Step loss (adopted at M2):** `step.loss_sum` = PAIR over the shard `loss_sum` values in shard order. `step.tokens` = Σ shard tokens.

### 5.2 Readings adopted at M5a (GPT ops; golden hashes depend on every one)

Reference code: `crates/theseus-bits/src/gpt.rs`. "DOT" is the §4 chain `c = fma(a_k, b_k, c)` from +0.0.

1. **Model:** pre-norm blocks `x + attn(norm(x))`, `x + ffn(norm(x))`, a final norm and a head tied to the token embedding. RMSNorm, GELU-tanh, a learned position table (no RoPE, N12), no biases.
2. **Canonical tensor order:** `wte [V,d]`, `wpe [T_ctx,d]`; per layer `ln1 [d]`, `wq, wk, wv, wo [d,d]`, `ln2 [d]`, `w1 [d,d_ff]`, `w2 [d_ff,d]`; then `lnf [d]`. Matrices are in x out. Head `h` of d_h = d/H uses columns `[h·d_h, (h+1)·d_h)`.
3. **Embedding:** `x = wte[tok] + wpe[pos]`. Its gradient is scatter-added into zeroed tensors, a CHAIN over tokens in (sample, position) order.
4. **Tied head:** `logits = h·wteᵀ`. The head's part of `dwte` is a DOT over all shard tokens in order; then `dwte = head_part + embedding_part` (one add).
5. **Linear layers:** `dW = xᵀ·dy` is a DOT over all shard tokens, samples in order.
6. **RMSNorm:** `q = SUM8(x⊙x)`, `s = sqrt(q / f32(d) + ε)`, ε = `0x3727c5ac` (1e-5), `h = x / s`, `y = g⊙h`. Backward: `u = dy⊙g`, `k = SUM8(u⊙h) / f32(d)`, `dx = (u − h·k) / s`, `dg` = DOT over tokens of `(dy, h)`.
7. **Attention forward:** `score_ij = DOT(q_i, k_j) / sqrt(f32(d_h))` for j = 0..=i only; softmax as softmax-CE (§4, §5.1 item 7); `o_i` = DOT over j = 0..=i of `(p_ij, v_j)`.
8. **Attention backward:** `dp_ij = DOT(do_i, v_j)`; `c_i = DOT(p_i, dp_i)` over j ascending; `ds_ij = (p_ij·(dp_ij − c_i)) / sqrt(f32(d_h))`; `dq_i` = DOT over j ≤ i of `(ds_ij, k_j)`; `dk_j` = DOT over i ≥ j, ascending, of `(ds_ij, q_i)`; `dv_j` = DOT over i ≥ j of `(p_ij, do_i)`.
9. **Residuals:** backward is `dx = d_out + d_norm` (one add). Into the first norm's output: `(dh_q + dh_k) + dh_v`.
10. **GELU:** `u = K·(x + C·((x·x)·x))`, `t = tanh(u)` (§4), `y = (0.5·x)·(1 + t)`. Backward: `dy·(0.5·(1 + t) + ((0.5·x)·(1 − t·t))·(K·(1 + C3·(x·x))))`. K = `0x3f4c422a`, C = `0x3d372713`, C3 = `0x3e095d4f`. No fma in either line.
11. **Loss:** one softmax-CE per token over the vocabulary, `dz` un-normalized; the shard loss is a CHAIN over tokens in (sample, position) order; the token count is n·T.

### 5.3 Readings adopted at M5b (the GPT run; golden hashes depend on every one)

1. **Model config in R:** `"model":{"kind":"gpt","vocab":256,"ctx":C,"d":D,"heads":H,"layers":N,"d_ff":F}`, H dividing D. The M5 run (`tools/gpt.json`) is C = 128, D = 128, H = 4, N = 5, F = 512: 1,033,600 parameters.
2. **Tensor names** in commits: `wte`, `wpe`, then per layer l `b<l>.ln1`, `b<l>.wq`, `b<l>.wk`, `b<l>.wv`, `b<l>.wo`, `b<l>.ln2`, `b<l>.w1`, `b<l>.w2`, then `lnf`, in the order of §5.2 item 2. Clip (§4) takes one `q_p` per name, in that order.
3. **S₀:** RMSNorm gains are 1. Every other element is uniform in [−a, a), with a = 1/√rows for a matrix (in x out) and a = 1/√d for `wte` and `wpe`: `u = f32(r >> 8) / 2²⁴`, `x = (u + u − 1)·a`, r = `Philox(key = (seed_lo, seed_hi), ctr = (tensor index, element index, 0, 1))[0]`, the MLP's stream (§5.1 item 4). No layer-dependent scaling.
4. **Dataset:** a byte-level corpus (the token is the byte, vocabulary 256): the files concatenated in the sorted order of their paths, cut into non-overlapping records of C + 1 bytes, the remainder dropped. Inputs are bytes 0..C of a record and targets are bytes 1..C+1. `record_bytes` = C + 1 and `tokens_per_sample` = C. The M5 file is `tools/gpt_corpus.bin`, made once by `theseus gen-data <out> --text <design/*.md and research/*.md>` and committed, so later edits to those documents do not change R.
5. **Packed GEMM** (AVX2 kernel): A and B are copied into 6-row and 16-column panels. k runs in ascending blocks of 256 and each tile starts from the values already in C, so every element is still the single chain of §4. No partial sum is started from zero and added: this is not split-K. The scalar kernel adds term p to a whole output row before term p + 1, the same chain per element.

## 6. Persistence specification (format `theseus.store/1`)

### 6.1 Layout

```
<run>/
  genesis.json                R (published once; also the flock target, never deleted)
  objects/<sha256>            durable state blobs
  commits/<t:010>.json        durable commit records
  tmp/                        durable-side temp files (O_EXCL, name <role>-<pid>-<n>)
  scratch/<commit>/<s:04>.grad   ephemeral shard gradients, never fsynced
  scratch/tmp/                 init fsyncs scratch/: `run` never recreates this
  control.json                physical: target workers, kernels, threads (optional)
  log/events.jsonl            physical diagnostics, coordinator-only writer, untrusted
```

Every name taken from disk or from a message is validated: hashes must be exactly 64 lowercase hex characters and t must be all decimal digits. Nothing else is ever joined to a path.

### 6.2 Canonical JSON

- UTF-8, ASCII only, no whitespace, keys in the schema order below.
- Integers are decimal. Hashes are lowercase hex.
- **f32 values are strings `"0x%08x"` of their bit pattern. Floats never appear in decimal.** Decimal parsing of a float in Python goes through f64, which risks double rounding.
- Check: `json.dumps(json.loads(b), separators=(",",":")).encode() == b`.

`genesis.json`:
```
{"format":"theseus.genesis/1","spec":"theseus-spec/1",
 "model":{"kind":"mlp","d_in":32,"d_hidden":64,"d_out":8,"act":"tanh"},
 "opt":{"lr":"0x…","beta1":"0x…","beta2":"0x…","c1":"0x…","c2":"0x…","eps":"0x…","wd":"0x…","clip":"0x…","warmup":20},
 "steps":300,"batch":64,"shards":8,"seed":"<u64>",
 "data":{"sha256":"…","records":4000,"record_bytes":132,"tokens_per_sample":1},
 "init":"<sha256 of S₀ object>","parent":null}
```

### 6.3 Commit record `commits/<t>.json`

```
{"format":"theseus.commit/1","run":"<run_id>","t":5,"parent":"<sha256 of commit t−1 bytes>"|null,
 "state":{"object":"<sha256>","bytes":<n>,
          "tensors":[{"name":"w1","shape":[32,64],"param":"<sha>","m":"<sha>","v":"<sha>"},…]},
 "opt":{"p1":"0x…","p2":"0x…"},
 "step":null | {"lr":"0x…","tokens":64,"loss_sum":"0x…","gnorm":"0x…","kappa":"0x…",
                "shards":[{"s":0,"samples":"<sha>","grad":"<sha>","loss_sum":"0x…"},…]}}
```

- `step` describes the transition from Cₜ₋₁ to Cₜ. It is null for t = 0.
- **A commit record contains only logical values, so it is byte-identical across physical executions (G1).** Provenance (which worker, which kernel, timing) goes to `log/`.

### 6.4 State object

- θ for every tensor in canonical model order, then all m, then all v.
- f32 little-endian, no header, no padding.
- The name is its SHA-256. Per-tensor segment hashes are in the commit.

### 6.5 Shard gradient file

The header is 132 bytes, little-endian:

| Field | Size |
|---|---|
| magic `THSG` | 4 |
| version u32 = 1 | 4 |
| commit hash | 32 |
| s u32 | 4 |
| n_floats u64 | 8 |
| tokens u32 | 4 |
| loss_sum bits u32 | 4 |
| samples hash | 32 |
| flags u32 (bit 0: non-finite seen) | 4 |
| reserved u32 = 0 | 4 |
| payload SHA-256 | 32 |

The payload follows: n_floats f32 LE, the un-normalized shard gradient in canonical tensor order.

A reader rejects the file, deletes it and recomputes the shard on any of:
- a magic or version mismatch;
- a path vs header mismatch;
- a wrong length;
- a payload hash mismatch.

## 6b. Optional features (added 2026-12-28; all physical, none changes a committed byte)

1. **Snapshot cadence, `--snapshot-every k`** (default 1). Every step still writes and fsyncs its commit record, byte-identical to k = 1. The state object is persisted only for t divisible by k and for t = T.
   - **Recovery (replaces the single-step head check in R5):** load the newest snapshot at or below the head, replay to the head, and byte-compare every recomputed commit record. A mismatch exits 5. An existing head object must also verify.
   - **Missing head object:** not an error when replay reproduces the record (k is not stored on disk). A corrupt object still exits 5.
   - **Retention:** the newest snapshot at or below each retained commit is kept.
   - `check.py --snapshot-every k` verifies the record chain between snapshots.
2. **Dual execution, `--dual-exec`.** Each shard counts only after both kernel variants publish the same hash at its address; scratch gradients are not reused. A mismatch exits 4, commits nothing, and renames the step's scratch directory to `<hash>.alarm`. Reduce, clip and AdamW are also run twice before publishing. Only clip has two kernel variants, so for reduce and AdamW this catches transient faults, not a bug in that code. It contains value faults in one execution, not common-mode bugs.
3. **Head repair, `theseus repair <run>`.** Recomputes a missing or corrupt state object by replay from the newest intact snapshot, checks it against the recorded hash, moves a corrupt file to `*.corrupt`, then publishes. No intact ancestor or a hash mismatch exits 5 and changes nothing.

Workers may read a hash-verified state from `scratch/<commit>/state`. A `done` message carries the gradient hash, and a task may override the kernel.

## 7. Oracles and classification

### 7.1 Golden execution

W = 1, threads = 1, scalar kernels, no faults, commit every step. Its head-manifest hash is the **golden hash**. Because every manifest chains its parent, one hash covers the whole history.

### 7.2 First-divergence rule

Compare commit t of a run against golden commit t for t = 0, 1, …. The first t whose bytes differ is the divergent step. Within it, the first differing field, in the order `run`, `parent`, `step.shards[s].samples`, `step.shards[s].grad`, `step.{loss_sum, gnorm, kappa, lr}`, `opt`, `state.tensors[*]`, gives the localization:

| First differing field | Meaning |
|---|---|
| `samples` | data/plan bug (G2) |
| `grad` with equal samples | worker compute bug: trace-replay shard s |
| all shards equal, `gnorm`/`kappa`/state differ | reducer, clip or optimizer bug |
| t = first step after a restart and `parent`/state differ | recovery bug |
| `run` | identity bug (G9) |

### 7.3 Class rule

At the divergent step the input S_t is identical by construction. Let δ be the relative difference of the divergent tensor in the max norm: max|a−b| / max(max|a|, max|b|), the measure F2 used to set the thresholds below. It is not the largest element-by-element relative difference, which cancellation and near-zero elements make large for any reordering.

δ is measured **only on the divergent tensor**, never on anything computed from it (Adam state turns a tiny gradient difference into a large relative one):
- a state tensor: from the two retained state objects; `unclassified` if one was pruned;
- a scalar held by the commit (`loss_sum`, `gnorm`, `kappa`, `lr`): on that value;
- a shard grad: the commit holds only its hash, so the class is `unclassified (divergent tensor not retained)`, unless the grad is materialized by trace replay from S_t with the reference and the suspect binary (`check.py --replay-bin`). δ counts only if the reference replay matches the golden hash and the suspect replay matches the run's hash; over the grad, δ is the largest per-tensor value. If the suspect replay gives the golden grad instead, the committed grad was not produced by this step's shard computation (for example a wrongly addressed scratch file), and the class is `provenance`;
- anything else (`parent`, `opt`): `unclassified`.

- **order** (suspected): δ ≤ 1e-5 and the differing inputs are a reordering. Confirmed by trace replay showing a differing op whose inputs are equal as multisets.
- **semantic**: δ > 1e-3, or differing sample hashes, or a trace op whose inputs are equal but whose output differs by more than order-level error.
- **provenance**: replay of the suspect binary from S_t reproduces the golden value, so the committed value did not come from this step's computation (addressing, fencing or storage fault, not arithmetic).
- **unclassified**: anything in between. It is reported as such; a guess is never forced.
- [Verified F2]: order bugs sat at 9.2e-8 and semantic bugs at ≥ 3.3e-2. An f64 re-run classifier is optional (`PLAN.md` M5).

## 8. Non-guarantees (V1)

| ID | Not guaranteed | Expect instead |
|---|---|---|
| N1 | Bitwise equality on GPUs or GPU↔CPU | V1 is CPU only |
| N2 | Equality on untested ISAs/OSes (ARM, AVX-512, macOS, Windows, musl) | Expected from IEEE + owned transcendentals; promised only after CI on that platform |
| N3 | Equality with PyTorch/NumPy | Within the math oracle tolerance |
| N4 | Equality across spec versions | A new spec version is a new R |
| N5 | Any behaviour after NaN/Inf | Deterministic halt at the same t |
| N6 | Model quality or convergence | exp ≤ 0.94 ULP, log ≤ 2.85 ULP, tanh has cancellation near 0 |
| N7 | Throughput, latency or liveness SLOs | §2.1 |
| N8 | Containment of value faults (bugs, SDC, malicious workers) | Detected by the oracles (G8). Optional dual execution, `PLAN.md` M6 |
| N9 | Durability on NFS/FUSE network filesystems or disks that ignore flush | - |
| N10 | W > L doing useful parallel work; changing R without a fork | Extra workers idle; G9 refuses the change |
| N11 | bf16, fp16, int8 | fp32 only |
| N12 | Ops outside the catalogue: MoE, BatchNorm, in-batch negatives, RoPE, dropout | They mix samples or need unspecified functions |
| N13 | Wall-clock-dependent behaviour | Time decides *when*, never *what* |
| N14 | Adaptive data policies (curricula driven by model feedback) | Out of V1. A later version logs policy as an input record (research E8) |
| N15 | Exactly-once **external** side effects | At-least-once, keyed by t, after durability (G4) |
| N16 | Readers of old commits during GC | Retained objects only. A reader may get "pruned", never wrong bytes |

## 9. Changes from contract v0 (`research/SPEC_PROMISES.md`)

| v0 | v1 | Why |
|---|---|---|
| G1 "state of every committed step equals F^t(S₀)" | **Prefix of the canonical history, byte for byte, over the whole commit record** | Covers early stops and halts. Makes the manifest itself the oracle: one hash, not a state comparison |
| G3/G7 "visible = link exists; durable = after dir fsync" | Protocol readers fsync before listing, so they only ever observe durable commits | Removes the visible-but-not-durable window as an observable state |
| G4 silent on side effects | Side effects are at-least-once, keyed by t, after durability | Exactly-once external effects are not achievable without the consumer's cooperation |
| G5 "split-brain is harmless" | flock for exclusivity + link CAS for safety; GC is the only lock-dependent operation | Found during design: concurrent GC could delete an uncommitted object that a stale coordinator is about to commit (`ARCHITECTURE.md` §8, AR-3) |
| G5 "crashed or zombie cannot corrupt" (no scope) | Scope limited to crash, pause and message faults; value faults are detection only (N8) | A buggy worker that publishes first under the correct address is not contained. Claiming otherwise would be false |
| Gradient key `(R, t, s, H(S_t))` | `(commit_hash(Cₜ), s)` | One field that already binds R, t and S_t |
| "Sample consumed exactly once within an epoch" (epoch edge undefined) | Stream positions; batches straddle epochs; exactly once per epoch | No dropped tail, no undefined edge |
| G8 "first divergent (t, shard, op)" | Automatic to (t, field, shard, tensor); op via trace replay; explicit "unclassified" | The op level needs a re-execution. Classification is a rule with a confidence band, not a certainty |
| "W must divide L" (merge study) | Removed | [Verified F2: W = 3, L = 8 bitwise] |
| Hyperparameters as decimal | f32 bit patterns in R | Avoids double rounding in independent checkers |
