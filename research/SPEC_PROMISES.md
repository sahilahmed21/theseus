# Theseus V1: system promises and focused research

Date: 2026-12-25. Status: **contract draft v0**. Every architecture decision is judged against §1. Sections §2–§6 answer the five focused questions with evidence.

Labels:
- **[Exec]** run here (output files in `research/experiments/`)
- **[Insp]** code or asm read
- **[Doc]** primary source
- **[Inf]** engineering inference
- **[Rec]** decision

---

## 0. Answers in one line each

| Area | Question | Answer |
|---|---|---|
| Numerical determinism | Identical results across every op needed to train a GPT? | **Yes, by construction, inside a stated platform class.** Every op in the V1 catalogue (§2.2) reduces to IEEE-754 correctly rounded basic ops (+ − × ÷ √ fma) in a spec-fixed order, plus integer ops. Tested so far: GEMM, sums, exp, log (exhaustive over 2³²). Not yet tested: the attention/embedding backward passes and AdamW. |
| Logical sharding | Gradient independent of worker count? | Fix the **logical** shards L and the reduction tree over shards. Workers only decide *who* computes a shard. This needs a sample-separable loss normalized by the **global** token count (§3). W need **not** divide L. |
| Transactional training | What is a committed step? | Step t is committed **iff** `commits/<t>` exists. It is created by `link(2)` (first writer wins) from a fully fsynced manifest whose objects are all fsynced, content-addressed and already in place. Nothing of step t is reachable before that syscall (§4). |
| Recovery | Persist vs reconstruct? | **Persist:** θ, Adam m and v, t, β-products, and the run identity (once). **Reconstruct:** RNG (counter-based), data position (a function of t), shard assignment, every physical choice. Committing every step costs ≈ 2F/(BW·T) ≈ 0.5% on CPU (§5). |
| Verification | Math bug vs distributed bug? | Two independent oracles. **(a) The bitwise oracle:** any physical run must equal the 1-worker golden run, and any difference is an execution bug. **(b) The math oracle:** gradient check and an f64 differential run against an independent implementation, which catches bugs present in both. A run-in-f32-and-f64 test separates "order" from "semantic" bugs (§6). |

---

## 1. The contract

### 1.1 Definitions

- **Run identity** `R = H(spec_version, model_config, hyperparams, lr_schedule, seed, dataset_manifest, tokenizer, B, L, chunking, S₀)`. This is everything that may legitimately affect bits. Nothing else may.
- **Logical step function** `F_R`: `S_{t+1} = F_R(S_t, t)`. Here `S = (θ, m, v, t, β₁ᵗ, β₂ᵗ)`.
- **Physical execution**: anything not in R. That covers:
  - the worker count W, the shard→worker map, threads and the kernel variant (scalar/AVX2/…);
  - process placement, timing, crashes, restarts and retries;
  - the checkpoint cadence.
- **Committed history**: the chain of manifests `C₀ … Cₙ` in `commits/`, each holding the hash of its parent.
- **Platform class P (V1)**: x86-64 Linux, Rust ≥ 1.80 (RFC 3514 float semantics). Kernels are AVX2+FMA or scalar with correctly rounded fma, and the MXCSR is at its defaults (no FTZ/DAZ).

### 1.2 Guarantees

Each guarantee lists how it is checked. "Tested" means a harness exists here today.

| ID | Promise (formal) | Checked by | Status |
|---|---|---|---|
| **G1 Determinism** | For a fixed R on P, the state of every committed step is `S_t = F_Rᵗ(S₀)` bit for bit, whatever the physical execution. | Hash equality against the golden 1-worker run, per step | Kernels: tested (M2, F1). Full step: S2 |
| **G2 Logical data consumption** | Step t consumes exactly the sample multiset `D_R(t)`, a pure function of (R, t). Within an epoch each sample is consumed exactly once. W, failures and restarts do not change it. | Per-shard sample-id hashes in every manifest, compared to the plan | Design (E3 sim) |
| **G3 Atomic visibility** | Every reader (recovery, evaluator, exporter) sees either all of step t's state or none of it. No partial step is reachable from `commits/`. | Enumerated crash points (F3 H4); independent checker | Tested for process crash (F3) |
| **G4 Exactly-once** | Each t appears exactly once in the committed history, in order, with no gaps. Retried or duplicate shard work cannot change `S_{t+1}`. | Checker: chain t = 0..n, parent hashes; duplicate injection | Tested: commit race (F3 H1); dedupe (E3) |
| **G5 Fault containment** | A crashed, slow, partitioned or zombie worker or coordinator can delay progress. It cannot make a committed state differ from `F_Rᵗ(S₀)`. | Zombie and split-brain injection; G1 hash | E3 sim; design §4.4 |
| **G6 Complete recovery** | After a crash of any subset of processes, recovery resumes from the highest valid commit. Weights, optimizer state, RNG position and data position all equal the uninterrupted run's at that t. | Crash at every action point, then run to the end and compare the final hash | F3 (state chain); full: S4 |
| **G7 Durability** | An acknowledged commit (after `fsync(commits/)`) survives a process crash. On local filesystems that honour fsync, it also survives power loss. | kill -9 (tested); LazyFS dropping unfsynced writes (planned) | Process crash only |
| **G8 Detectability** | Any violation of G1–G6 that the harness observes is reported as the first divergent (t, shard, op), and classified as *order*, *semantic* or *commit*. | Negative controls must be detected (§6.4) | F2, F3 controls detected |
| **G9 Identity integrity** | Resume refuses an R that differs from the committed R. A change is an explicit *fork*: new R, with the parent commit recorded. | Resume with changed B, L, lr or seed must fail closed | Design (fixes the E10-B class) |

### 1.3 What we do NOT guarantee (V1)

| ID | Non-guarantee | Why / what to expect instead |
|---|---|---|
| N1 | Bitwise equality across GPUs, or between GPU and CPU | V1 is CPU only. GPU kernels need split-K or atomics, and OPEN-1B pays ≈5–7× for that. |
| N2 | Equality across ISAs we have not tested (ARM NEON, AVX-512, other OSes) | *Expected* from IEEE rules, but **not promised** until CI on that ISA is green. |
| N3 | Equality with PyTorch, NumPy or any outside framework | Only within the tolerance of the math oracle (§6). |
| N4 | Equality across spec versions | spec v0 → v1 may change bits. That is a new R. |
| N5 | Any behaviour after NaN/Inf | The step aborts and the run halts. NaN payload bits are not deterministic in Rust (RFC 3514). |
| N6 | Model quality, convergence or accuracy | We promise *reproducibility*, not goodness. exp and log are ≤0.94 and ≤2.85 ULP, not correctly rounded. |
| N7 | Throughput or latency SLOs; liveness when all storage is lost | Only safety is promised. |
| N8 | Byzantine (malicious) workers | Workers are trusted to run the binary. Determinism makes spot-check replay possible (Verde-style), but it is not in V1. |
| N9 | Durability on NFS or FUSE network filesystems, or disks whose caches ignore flush | fsync semantics are outside our control. |
| N10 | W > L, or changing B/L/lr mid-run without a fork | A change of identity is a fork (G9). |
| N11 | bf16, fp16 or int8 | fp32 only. Einstein showed that low precision amplifies order noise. |
| N12 | Ops outside the catalogue (§2.2): MoE routing or aux losses, BatchNorm, in-batch contrastive negatives, RoPE (until own sin/cos), dropout (until Philox is specified) | These mix samples or need unspecified functions. |
| N13 | Time-dependent behaviour | Wall clock may decide *when* to commit, never *what* the bits are. |

---

## 2. Numerical determinism: every op needed to train a GPT

### 2.1 Why a guarantee is possible at all (mechanism)

- IEEE-754 requires +, −, ×, ÷, √ and fusedMultiplyAdd to be **correctly rounded** [Doc, IEEE 754-2019 §5.4]. Therefore a fixed sequence of those ops on fixed inputs gives the same bits on *any* conforming implementation.
- Determinism therefore becomes a property of the **spec**: the sequence and order of ops. It is no longer a property of the machine.
- Each implementation (scalar, AVX2, …) is then checked by *differential testing* against the spec's reference loop.

What can break the chain, and the V1 rule for each:

| Hazard | Evidence | V1 rule |
|---|---|---|
| Reduction order depends on threads, tiles or batch | M1 [Exec]: OpenBLAS 9 of 11 shapes by thread count; batch M ≤ 8 | Own kernels with the sequential-K chain (M2: 380 of 380 variants bitwise) |
| libm transcendentals differ by platform | F1 [Exec]: our exp ≠ glibc `expf` on 0.456% of inputs. glibc is near correctly rounded (0.502 ULP); other libms are not promised to match | Own exp/log (F1). Ban `f32::exp/ln/powf/powi/sin/cos/tanh` via `clippy::disallowed_methods` |
| Approximate instructions (`rcpps`, `rsqrtps`) differ by vendor | [Doc] O'Callahan: AMD Zen RSQRTSS gives 3d7ff800 where Intel gives 3d7ff000 | Banned. Use `sqrt` then a true division |
| Compiler contraction or reassociation | Rust never uses fast-math. Per RFC 3514, non-NaN results follow IEEE; NaN bits are non-deterministic [Doc] | No `fast-math` intrinsics; NaN aborts the step (N5) |
| `powi` lowers to compiler-rt `__powisf2`; LLVM folding may differ | [Insp] asm, rustc 1.99.1 | β-products are stored in the state; `powi` is banned |
| FTZ/DAZ set by some linked library | [Inf] | Assert the MXCSR at start-up and at every step |
| Float atomics or racy accumulation | [Inf] | No shared float accumulators. Each thread owns its output rows (M2) |
| Integer→float conversion of token counts above 2²⁴ | [Inf] | Deterministic anyway; document it, and assert count < 2²⁴ per step |

### 2.2 Op catalogue (V1 GPT: learned positions, pre-RMSNorm, causal MHA, GELU-tanh or SiLU MLP, tied or untied head, AdamW, global-norm clip)

| Op | Fwd reduces over | Bwd reduces over | Spec rule | Status |
|---|---|---|---|---|
| Token/pos embedding gather | n/a | **token occurrences (scatter-add)** | Within a shard, accumulate in token-position order. Across shards, a fixed tree | Untested |
| RMSNorm | hidden (Σx²) | hidden (2 row sums) | SUM spec; `sqrt` + division, no rsqrt | SUM tested (M2) |
| Linear `XW` | K = d_in | dX: d_out; **dW: tokens** | GEMM sequential-K; dW per shard, then a tree over shards | Fwd tested (M2); transposed variants untested |
| Attention QKᵀ, ·PV | head dim; keys | keys; queries | GEMM spec; scale is a spec constant | via GEMM |
| Causal mask | n/a | n/a | **Loop bounds j ≤ i, never −∞ + exp.** The spec exp clamps at −87, so a masked position would leak 1.6e-38 [Exec, F1 spec] | Design |
| Softmax | keys (max, Σexp) | keys (row dot) | max is order-free; own exp; SUM spec | exp tested exhaustively (F1) |
| GELU-tanh / SiLU | n/a | n/a | tanh(x) = 1 − 2/(exp(2x)+1), and sigmoid, from the spec exp | Via F1 |
| Cross-entropy | vocab (logsumexp) | vocab | max, exp, SUM, own log | log tested exhaustively (F1) |
| Loss normalization | n/a | n/a | Divide by the **global** token count N_R(t), known from the plan before the step | F2 |
| Cross-shard gradient sum | n/a | shards | Fixed pairwise tree over L shards, or fixed-point (E6) | F2 (Python), E6 |
| Global-norm clip | all params | n/a | SUM over params in fixed parameter order, then sqrt, then `min(1, c/(‖g‖+ε))` | Untested |
| AdamW | n/a | n/a | Spec formula with explicit fma placement; β-products in state; LR schedule warmup + linear or own cos | Untested |
| Data sampling | n/a | n/a | Philox-4x32 counter keyed by (seed, epoch, index); a Feistel permutation; integer only | E3/E4 sim |
| Init S₀ | n/a | n/a | S₀ is an **input** (its hash is in R). How it was generated is irrelevant to G1 | Design |
| Dropout | n/a | n/a | Out of V1 (N12). Later: Philox mask keyed (t, shard, layer, pos) | Excluded |

**Verdict.** No op in the catalogue needs anything beyond IEEE basic ops and integer ops. Every op therefore has a deterministic spec.
- Tested: the GEMM forward shape, SUM, exp and log.
- Untested: the transposed GEMMs, the scatter-add embedding backward, causal attention end to end, clip and AdamW.

Those are S1/S2 acceptance items. Each one needs a scalar ≡ AVX2 ≡ reference test.

### 2.3 F1: exhaustive exp/log [Exec]

`m2_canon_kernels/src/bin/f1_transcendentals.rs`, all 2³² inputs, 12 threads, 2 min 11 s:

- scalar vs AVX2 bit mismatches (exp and log together): **0**
- exp on [−87, 88] (2.24e9 inputs): max **0.939 ULP**; 99.54% correctly rounded
- glibc `expf` on the same inputs: max 0.502 ULP; 99.99% correctly rounded; **differs from the spec exp on 10,197,725 inputs (0.456%)**
- log on positive normals (2.13e9): max **2.845 ULP**; 99.03% correctly rounded

Consequence: the spec exp is exactly reproducible and accurate to within one ULP. Using libm instead would silently change 0.46% of softmax inputs between this machine and a machine with a different libm.

---

## 3. Logical sharding: gradient independent of physical worker count

### 3.1 The theorem we rely on (sample separability) [Inf]

Suppose the loss is `ℒ = (1/N) Σ_{samples i} Σ_{tokens j∈i} ℓ(θ; i, j)` and no op mixes samples. Then the gradient is `∇ℒ = (1/N) Σ_s g_s`, where `g_s = Σ_{i∈s} Σ_j ∇ℓ`.

- Fix the shards s (the L logical shards, part of R), the order inside each g_s (the kernel spec) and the tree over s.
- Then ∇ℒ has a fixed evaluation tree, whatever the worker count.
- Workers change **only who evaluates each g_s**.

Conditions (each is a design rule):

1. **No cross-sample op.** A GPT forward pass is per sequence. BatchNorm, MoE capacity dropping, aux load-balance losses and in-batch negatives violate this (N12).
2. **N is global.** It comes from the plan, never from a per-worker count (F2 `mean_bug`).
3. **The shard is the atomic unit.** Microbatching *inside* a shard must follow a spec-fixed chunking. E7 showed that splitting a shard into microbatches changes 68–69% of elements.
4. **Packing is part of the sample.** Sequences are packed offline into fixed windows, and attention is masked per document, or the window is the sample (OPEN-1B does the latter).
5. **Correction to the merge study:** W does **not** need to divide L for correctness, only for load balance. F2 shows W=3 with L=8 is bitwise identical.

### 3.2 F2 result [Exec] (`f2_shard_bug_classifier.py`; 16 variable-length sequences, 525 tokens, L=8)

```
spec      float32 vs W=1 -> W=2: bitwise, W=3: bitwise, W=4: bitwise, W=8: bitwise
spec      float64 vs W=1 -> W=2: bitwise, W=3: bitwise, W=4: bitwise, W=8: bitwise
order_bug float32 vs W=1 -> W=2: 9.2e-08, W=3: 9.2e-08, W=4: 9.2e-08, W=8: bitwise
order_bug float64 vs W=1 -> W=2: 1.7e-16, W=3: 1.7e-16, W=4: 1.7e-16, W=8: bitwise
mean_bug  float32 vs W=1 -> W=2: 5.0e-01, W=3: 3.3e-02, W=4: 1.7e+00, W=8: 3.1e+00
mean_bug  float64 vs W=1 -> W=2: 5.0e-01, W=3: 3.3e-02, W=4: 1.7e+00, W=8: 3.1e+00
```

- The order bug **hides at W=8**: a sequential sum over 8 worker partials happens to equal the 1-worker order. Testing a single alternative W can miss it. **Sweep W ∈ {2, 3, 4, L}, including non-divisors.**
- `mean_bug` is the per-worker normalization class, the same class as the 2024 HF gradient-accumulation loss bug [Doc: HF blog, Unsloth 2024-10-15]. Its size does not shrink with precision, which is the signature of a semantic bug.

### 3.3 Interface consequence [Rec]

```
plan(R, t)       -> [ShardSpec{ s, sample_ids, token_count } ; L],  N_R(t) = Σ token_count
worker(S_t, ss)  -> GradObj{ key=(R, t, s, H(S_t)), sum_grad (un-normalized), sample_hash }
reduce(objs)     -> G = tree_s(sum_grad_s) / N_R(t)       # only the reducer divides
```

---

## 4. Transactional training: what a committed step is

### 4.1 Definition [Rec]

Step t is **committed** iff the file `commits/<t>.json` exists. That file is created by `link(tmp, commits/<t>.json)` and fails with EEXIST if the file already exists. It may be created only after all of the following:

1. Every object the manifest references (θ, m, v shards) is written to a temp file, fsynced, renamed to `objects/<sha256>`, and the directory fsynced.
2. The manifest `{R, t, parent=H(C_{t−1}), objects[], per-shard {sample_hash, grad_hash}, N_R(t)}` is written to a temp file and fsynced.

After the link, `fsync(commits/)` makes the commit **acknowledged** (durable). Only then may side effects of step t run: metrics, evaluation, exports. This is output commit, as in Calvin and ARIES.

Two levels:
- **visible** = the link exists (enough for process-crash recovery);
- **durable** = after the dir fsync (needed for power loss).

### 4.2 Why `link`, not `rename` [Exec, F3 H1]

200 rounds of 8 processes racing to commit the same t:

| Primitive | Rounds with exactly one winner |
|---|---|
| `os.link` | **200/200** |
| `os.replace` (rename) | **0/200**. All 8 "succeed" and the last one silently wins |

`rename` is atomic for visibility but is **not compare-and-swap**: it overwrites. `link` (or `renameat2(RENAME_NOREPLACE)`) gives first-writer-wins.

### 4.3 Crash points on a real filesystem [Exec, F3; ext4, process crash]

| Experiment | v0 protocol | In-place (HF-style: record first, contents after) |
|---|---|---|
| Random kill -9, 100 kills | 0 checks with a violation | **3 of 100** checks caught a torn step |
| Enumerated crash at every syscall boundary of one step | **0 of 26** points expose a partial step; 26 of 26 recover to the correct head | **19 of 20** points expose a torn step (first: an empty manifest) |

### 4.4 Fencing [Rec + Inf]

- **Workers: fence by input hash, not by generation number.** A gradient object's key includes `H(S_t)`. The reducer for t+1 reads only keys carrying the HEAD's `H(S_t)`. A zombie working on stale state writes under a different key, which no reader selects. Generation numbers are then needed only for diagnostics.
- **Coordinators: split-brain is harmless.** Two coordinators each try `link` for t+1. Exactly one wins (F3 H1).
  - Because F_R is deterministic, the loser's manifest should be byte-identical. The loser compares the bytes.
  - **A mismatch is a free G1 violation alarm.**
- Duplicate shard work produces identical bytes under the same content address. Writes are idempotent (G4).

---

## 5. Recovery: persisted vs reconstructed

### 5.1 State inventory [Rec]

| Item | Persist? | Where | Why |
|---|---|---|---|
| R (spec version, config, hyperparams, seed, dataset manifest, tokenizer, B, L, chunking, H(S₀)) | **once** | `genesis.json`, hash in every manifest | Defines F_R. A mismatch on resume is refused (G9) |
| θ, Adam m, v | **every commit** | objects/ | Cannot be rebuilt cheaply (only by replaying from S₀) |
| t, β₁ᵗ, β₂ᵗ | every commit | manifest | β-products avoid `powi` (§2.1) |
| RNG state | **no** | n/a | Counter-based: `Philox(seed, t, s, …)` |
| Data position | **no** (redundant `N_R(t)` and sample hashes stored as checks) | manifest | `D_R(t)` is a function of (R, t). Storing it as a cursor in physical units is root cause C3 |
| LR schedule value | no | n/a | A function of (R, t) |
| Adaptive data policy (if ever added) | **yes, as an input log** | `policy/<t>` | Not a function of (R, t). E8: feedback curricula turn noise into data divergence |
| W, shard→worker map, threads, kernel ids, hostnames | **never in bits**; logged for diagnostics | `log/` | Anything physical that reaches a bit breaks G1 |
| In-flight gradients of an uncommitted step | no | n/a | Recomputed. They are keyed by `H(S_t)`, so stale ones are simply ignored |

### 5.2 Commit cadence: is commit-every-step affordable? [Inf from E5 + M2]

- State bytes = 12P (θ, m, v in fp32). Step FLOPs ≈ 6PT, with T tokens per step.
- Commit time ≈ 12P/BW + c₀. Step time ≈ 6PT/F.
- The overhead ratio is therefore **≈ 2F/(BW·T)**, which is independent of P.
- With BW = 903 MB/s (E5, ext4, fsynced), F = 20 GFLOP/s (M2, 1 thread) and T = 8192: **≈ 0.54%**, plus c₀ ≈ 2 ms.

Consequence: V1 commits every step. Replay between commits is then needed only for the in-flight step.
- This keeps recovery trivial.
- Determinism stays essential for G1, G2, G5 and the oracle (§6), but not for recovery speed.
- If T or BW is small, use a cadence of k steps. The Young/Daly optimum is τ ≈ √(2·C·MTBF); this formula was not re-derived here [Inf].

### 5.3 Recovery procedure [Rec]

1. Scan `commits/`.
2. Take the highest t whose chain validates: parent hashes, object hashes, R equal to genesis.
3. Garbage-collect objects not reachable from the chain.
4. Rebuild the plan `D_R(t+1)`.
5. Workers start stateless.
6. **Refuse** if the configured R ≠ genesis R. Otherwise E10-B happens: 80 samples silently skipped after a batch-size change.

---

## 6. Correctness verification: math bugs vs distributed bugs

### 6.1 Two independent oracles [Rec]

| Oracle | Compares | Catches | Cannot catch |
|---|---|---|---|
| **Bitwise (execution) oracle** | A physical run against the golden run (W=1, 1 thread, scalar kernels, no faults), per step and per shard hash | Any difference that is *not* in the math: order, commit, recovery, data and fencing bugs. By G1, every such difference **is** an execution bug | A bug present in F_R itself: the golden run has it too |
| **Math oracle** | The spec reference against an independent f64 implementation (e.g. PyTorch f64 on the same S_t and batch), within tolerance; finite-difference gradient checks | Wrong backward passes, wrong normalization, wrong Adam, loss defined wrong | Order and commit bugs; it never runs distributed |

They are orthogonal. Every bug is caught by at least one of them, provided both are run.

### 6.2 Classifying a bitwise mismatch [Exec F2 + Rec]

Rerun the same two physical configurations with the **f64 reference** kernels:

| f32 diff | f64 diff | Class | Example |
|---|---|---|---|
| 0 | 0 | none | spec |
| ~1e-7 relative | ~1e-16 | **order**: an evaluation-tree difference | `order_bug`, a microbatch split, BLAS threads |
| large | **same** large | **semantic**: the math depends on physical partition | `mean_bug` (per-worker normalization) |
| state differs right after a restart, and S before the crash matches | n/a | **commit/recovery** | torn checkpoint, cursor in batches |

### 6.3 Localization [Rec]

Each manifest carries `H(S_t)` plus, per shard, `sample_hash` and `grad_hash`. The first differing t is found by bisection (Verde-style). At that t:

- `sample_hash` differs → **data or plan** bug (G2).
- Same samples, `grad_hash` differs for shard s → **worker compute** bug. Rerun s with each kernel variant and threads=1 to find the op.
- All shard grads equal, but `S_{t+1}` differs → **reducer or optimizer** bug.
- `S_t` differs at the first step after a restart → **recovery** bug.

### 6.4 Negative controls (the harness must detect all of them) [Exec where noted]

| Control | Detected? |
|---|---|
| In-place commit (F3) | yes: 19 of 20 enumerated points |
| `order_bug`, `mean_bug` (F2) | yes, at W ∈ {2, 3, 4}; **order_bug is missed at W=8** |
| In-place, no-fence, no-dedupe commit variants (E3 sim) | yes |
| Split-K kernel (M2) | yes: 57,345 of 65,536 elements |
| Microbatch split inside a shard (E7) | yes: 68–69% of elements |

### 6.5 How the fault injector must work [Exec F3]

Random kill -9 is a **weak** oracle.
- It exposed the in-place bug in only 3 of 100 kills. The torn windows are microseconds of page-cache writes.
- Enumerated crash points (`os._exit` at every syscall boundary, as in E3 and ALICE) exposed it at 19 of 20.

The harness needs all three:
1. **enumerated fail points** per action (exhaustive within a step);
2. **random kill -9** (real timing, OS-level);
3. **LazyFS**, which drops unfsynced writes to simulate power loss. It is Jepsen's tool, needs only FUSE and costs ₹0 [Doc, VLDB'24].

ALICE found 60 crash vulnerabilities in 11 mature systems [Doc, OSDI'14], so the prior expectation is that we will find bugs.

---

## 7. Decision checklist (apply it to every architecture choice)

1. Does the choice let any physical quantity (W, threads, kernel, timing, hostname) reach a bit? It must not (**G1**).
2. Does it add a new place where step-t state becomes visible? There must be exactly one: the `link` (**G3**).
3. Does it add a side effect that is not idempotent, or not keyed by (R, t, s, H(S_t))? (**G4, G5**)
4. Is every new piece of state either in the persist table (§5.1) or provably reconstructible from (R, t)? (**G6**)
5. Does it change R? If so, it is a fork (**G9**).
6. Is there a negative control proving the harness detects its failure? (**G8**)

---

## 8. Not done / validation plan

- **Ops:** the transposed GEMMs, scatter-add, end-to-end attention, clip and AdamW need scalar ≡ AVX2 ≡ reference tests (S1/S2).
- **Power-loss durability:** G7 under power loss is untested. Next: run F3 under LazyFS.
- **Other platforms:** cross-ISA (ARM, AVX-512) and cross-OS runs (N2).
- **F2 scope:** F2 used NumPy and float64 as the "precision knob" on one machine. It shows the classifier logic, not our Rust kernels.
- **F3 scope:** Python on ext4, process crash only. The real runtime must repeat it in Rust.

---

## 9. Sources

- IEEE 754-2019 §5.4 (correctly rounded basic ops, fusedMultiplyAdd). Standard, not re-read here.
- Rust RFC 3514, float semantics: https://rust-lang.github.io/rfcs/3514-float-semantics.html
- R. O'Callahan, AMD vs Intel RSQRTSS: https://robert.ocallahan.org/2021/09/rr-trace-portability-diverging-behavior.html
- Pillai et al., *All File Systems Are Not Created Equal*, OSDI'14: https://www.usenix.org/conference/osdi14/technical-sessions/presentation/pillai
- LazyFS (Ramos et al., VLDB'24): https://www.vldb.org/pvldb/vol17/p3017-ramos.pdf; Jepsen integration: https://jepsen-io.github.io/jepsen/jepsen.lazyfs.html
- HF, *Fixing Gradient Accumulation*: https://huggingface.co/blog/gradient_accumulation; Unsloth 2024-10-15: https://unsloth.ai/blog/gradient
- OPEN-1B (topology-invariant data order): https://arxiv.org/html/2609.17380v1
- Verde (bisection to the first divergent op): https://arxiv.org/abs/2502.19405
- Prior Theseus evidence: `THESEUS_RESEARCH.md` (E3, E5, E7, E8, E10), `MERGE_THESEUS_EINSTEIN.md` (M1, M2).
