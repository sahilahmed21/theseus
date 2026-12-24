# Theseus × Einstein merge study

Date: 2026-12-25. Scope: should the two projects merge into one system ("train a small GPT across processes; kill -9 at random; go 4 → 2 → 8 workers; switch CPU kernel type partway; final weights match an uninterrupted run bit for bit"), and how should it be built?

Evidence labels: **[Exec]** run here, **[Insp]** read in code or asm, **[Doc]** paper or docs, **[Inf]** engineering inference, **[Rec]** recommendation.

---

## 1. Executive summary

**Decision.** Merge: yes. The headline claim needs a reframe, though, because most of it is already prior art.

**Findings.**

1. **The disagreement between the two notes is resolved.**
   - Einstein's finding F1 ("OpenBLAS sgemm is bitwise batch-, thread- and gemv-invariant") was measured on netlib reference BLAS, not on OpenBLAS. Einstein ran `/usr/bin/python3`. Its numpy 1.26.4 links `/usr/lib/x86_64-linux-gnu/blas/libblas.so.3.12.0`, which is single-threaded reference BLAS. The `OPENBLAS_NUM_THREADS` setting was therefore a no-op. [Insp]
   - On real OpenBLAS 0.3.29 [Exec, M1]:
     - Thread count changes 8 of 11 shapes at 2–8 threads, and 9 of 11 at 14 threads. This reproduces your number.
     - The non-FMA kernel families (Prescott, Nehalem, Sandybridge) change 11 of 11 shapes.
     - Batch invariance fails even at 1 thread: row 0 of `A[:M]@B` differs for M ≤ 8.
   - **Einstein F1 is wrong and should be retracted.**
2. **The fixed-order engine works and is cheap on CPU.** The Rust prototype (M2) follows one rule: one sequential FMA chain over K per output element, with parallelism and SIMD only over M and N. [Exec]
   - GEMM: all 380 variants bitwise identical across the 11 shapes, covering thread counts {1,2,3,4,8,14}, kernel {scalar, AVX2}, K-block {64, 256, K} and batch size. All matched the spec reference loop.
   - Sum: bitwise identical at all 9 lengths tested, across threads and kernels.
   - The negative control (split-K) differs in 57,345 of 65,536 elements, which shows the test can fail.
   - Cost: the naive, unpacked kernel runs at 0.37–0.85× OpenBLAS on one thread, and at 0.38–4.3× at 14 threads, where OpenBLAS threading collapses on skinny shapes.
3. **The headline demo is mostly prior art.**
   - OPEN-1B (Gensyn, arXiv 2609.17380) already trains a 1B model bitwise-reproducibly across topologies. Any step can be replayed on x86 or ARM CPUs, Apple GPUs or NVIDIA GPUs. The data order is "independent of world size, rank, number of nodes" and "allows for an elastic cluster topology". It costs roughly 5× (int8) to 6.8× slower than stock PyTorch. [Doc]
   - EasyScale (SC'23) gives bitwise-consistent elastic training across GPU count and type, with "D2" heterogeneous deterministic kernels. [Doc]
   - Verde/RepOps gives cross-hardware bitwise operators. Their compiled operators are proprietary; only the SDK is MIT. [Doc]
4. **The gap no rival owns** is crash consistency under real faults, checked by a one-hash oracle.
   - The OPEN-1B text has 0 hits for "crash", "torn", "atomic" or "fault injection". [Exec, grep of the arXiv HTML]
   - Theseus's field evidence (16 resume/elastic bugs; E10: a torn HF checkpoint, and 80 samples silently skipped) is exactly this class.
5. **What determinism buys Theseus, stated precisely:**
   - (a) Replaying more than one step between commits.
   - (b) Equivalence across worker counts.
   - (c) Most important: **a test oracle.** Correctness becomes "hash equals golden", so bugs are not hidden by numeric noise.
   - Recovery from a committed snapshot does *not* need determinism. [Inf]

**Recommendation.** [Rec]
- Build the merged system as **"a crash-consistent, elastic CPU trainer whose correctness is checked by one hash"**:
  - Einstein is the fixed-order kernel crate: the substrate, not the research claim.
  - Theseus is the commit protocol plus the chaos harness: the claim.
- Position it against OPEN-1B as "the fault side they don't test", not as "bitwise across topology", which they already have.
- Build order: four stages, with gates added (§10).

**Principal risks.**
- (1) Novelty is thin if the chaos harness finds nothing interesting.
- (2) The "what exactness costs" chart will show a *small* number on CPU. That is the honest result, and it contrasts with GPU, where OPEN-1B pays about 5–7×. Present it as that contrast.
- (3) Transcendentals and libm (§3.4) are an easy way to lose bitwise equality across machines.

---

## 2. Problem definition and current state

**Target behaviour (acceptance test).** H(final weights | chaos run) = H(final weights | uninterrupted 1-worker run). The chaos run includes:
- kill -9 of any process at any point;
- W going 4 → 2 → 8;
- a per-worker kernel switch mid-run.

**Requirements.**

| ID | Requirement | Type |
|---|---|---|
| R1 | Step function S_{t+1} = F(S_t, seed, t) is a pure function of logical coordinates only | functional |
| R2 | F is bitwise independent of: worker count W (in a declared set), threads per worker, kernel type, K-block/tile sizes | functional |
| R3 | Committed state is never torn; HEAD moves atomically; old generations are fenced | functional |
| R4 | Recovery after kill -9 of any subset of processes reaches the same final hash | functional |
| R5 | A harness enumerates or samples kill points and reports pass/fail with the first divergent step | functional |
| R6 | Measured cost of exactness vs OpenBLAS/PyTorch CPU | non-functional |
| R7 | ₹0, CPU-only, laptop (Intel Core Ultra 7 255U, 14 threads, AVX2+FMA, no AVX-512) | constraint |

**Current state.**
- *Theseus repo:* research only. E3 simulates the commit protocol in Python (112 of 112 crash points pass). E6 is the fixed-point all-reduce. E7 is the BLAS variance probe. There is no runtime. [Insp]
- *Einstein repo:* research plus Python and NumPy experiments, and a C/Rust dot snippet. There is no engine. [Insp]
- *New in this round:* `research/experiments/m1_openblas_variance.py` and `research/experiments/m2_canon_kernels/`, the Rust prototype.

**Assumptions.**
- A1: x86-64 with FMA is the baseline. Machines without FMA use software `fmaf`, which is slower but gives the same bits.
- A2: fp32 storage and fp32 accumulation. bf16 is out of scope for v1, because Einstein showed it multiplies order sensitivity.
- A3: The set of worker counts divides the number of logical shards L (for example L = 8 for W ∈ {1,2,4,8}).

---

## 3. Fundamentals and internal mechanics

### 3.1 Where order enters a training step

A step is: data → forward (GEMMs, norms, softmax, loss) → backward (GEMMs, the same reductions) → gradient sum across workers → Adam. Bits depend on the *evaluation tree* of every reduction (Einstein's root principle). The reductions:

| Reduction | Axis | Varies with W/threads/kernel in a stock stack? | Fix |
|---|---|---|---|
| Forward GEMM `X·W` | hidden (K) | yes: OpenBLAS M1 | sequential K chain per output (M2) |
| Backward `dX = dY·Wᵀ` | out-dim (K) | yes | same |
| Backward `dW = Xᵀ·dY` | **tokens** (K) | yes, and this is the axis that W splits | per-logical-shard chain, then fixed tree over shards |
| RMSNorm, softmax denominator, loss mean | row | yes (SIMD width, threads) | 8-lane + fixed-block tree (M2 `sum`) |
| Cross-worker gradient sum | shards | yes (ring order depends on W) | fixed tree over L logical shards, or fixed-point (E6) |
| exp/log in softmax and loss | n/a | yes, across libm builds | own implementation (§3.4) |

### 3.2 Why a fixed order is cheap on CPU (the key mechanism) [Exec + Inf]

High-performance CPU GEMM (the BLIS/OpenBLAS structure) already computes each C tile as an outer-product chain. SIMD runs across N, and the per-output accumulation runs sequentially over K inside registers. Order is lost only in two places:
- **K-blocking that starts each block's accumulator at zero and adds it to C.** This is cheap to avoid: load C into the accumulators at the start of the block. M2's `tile_avx2` does this.
- **Split-K threading or special small-M kernels.** These are what M1 detects: thread variance and the M ≤ 8 batch variance.

So "fixed order" forbids only split-K. That matters on GPUs, which need split-K and atomics to fill the SMs; there OPEN-1B pays about 5–7×. CPUs have few cores and can parallelize over M and N. **The only K axis that must be split is the token axis of dW across workers.** That split is a Theseus concern, handled by logical shards (E3) and a fixed tree (E6).

### 3.3 Why OpenBLAS varies (M1 mechanism) [Exec + Inf]

- Thread variance appears only in some shapes (8 of 11). That fits the threaded level-3 driver changing its partition and blocking with the thread count. Which internal path triggers it per shape was not traced in OpenBLAS source. [Inf, gap]
- Batch variance at M ≤ 8, even with 1 thread, fits a separate small-matrix or GEMV kernel path. [Inf]
- Prescott, Nehalem and Sandybridge have no FMA, so every product is rounded twice: 11 of 11 shapes differ. Haswell, Zen and SapphireRapids equal the default. On this AVX2-only CPU these appear to resolve to the same Haswell-class FMA kernels. [Inf]

### 3.4 Non-GEMM operations that break cross-machine equality [Insp, rustc 1.99.1 asm]

| Rust op | Lowers to | Deterministic across machines? |
|---|---|---|
| `f32::sqrt` | `sqrtss` | yes (IEEE correctly rounded) |
| `f32::mul_add` | `fmaf` libm call (or `vfmadd` with `+fma`) | yes (fma is correctly rounded by spec); the libm call is slow |
| `f32::exp` | `expf@GOTPCREL` (system libm) | **no**: differs between glibc versions, musl, macOS and Windows |
| `f32::powi` | `__powisf2` (compiler-rt) | **fragile**: LLVM may constant-fold it differently |

Rules [Rec]:
- Own `exp`/`log`/`tanh`, built from +, ×, fma and bit operations.
- Compute Adam's βᵗ as a running product stored in the state.
- Ban `f32::exp`/`ln`/`powi`/`powf` with `clippy::disallowed_methods`.
- Assert that the MXCSR FTZ/DAZ bits are clear at start-up.
- Rust never contracts a·b+c into an FMA and never reassociates. M2's scalar ≡ AVX2 result depends on that.

---

## 4. Architecture and end-to-end data flow (proposed) [Rec]

```
                 ┌────────────── coordinator (1 process) ──────────────┐
                 │ gen g, membership W, HEAD CAS, plan log, reducer    │
                 └──┬─────────────▲──────────────────────────▲─────────┘
     assign shards  │             │ shard-grad object ids     │ manifest(t+1)
   (g, t, s→worker) ▼             │                           │
  ┌ worker k (OS process, own threads, own kernel id) ┐   ┌ object store (dir) ┐
  │ load S_t (by hash) → for each logical shard s:     │──▶│ immutable, content- │
  │   batch = data(seed, t, s)  (Philox, sample units) │   │ addressed files;    │
  │   g_s = grad(S_t, batch)    (Einstein kernels)     │   │ write tmp+fsync+    │
  │   put g_s → id = H(g_s), tag (g, t, s)             │   │ rename+dirfsync     │
  └────────────────────────────────────────────────────┘   └─────────────────────┘
  reducer: G = fixed_tree(g_0..g_{L-1}) ; S_{t+1} = adam(S_t, G) ; put ; CAS HEAD t→t+1
```

**One traced operation (step t, W = 4, L = 8):**
1. The coordinator logs the plan `(g, t, {s0,s1→w0, …})`.
2. Workers compute whole logical shards. A shard is the atomic unit: E7 showed that splitting a shard into microbatches changes bits.
3. Each `g_s` is written once, content-addressed.
4. The reducer fetches by id, in shard order.
5. Fixed tree, then Adam, then write `S_{t+1}`, then the manifest, then CAS HEAD.

Ownership:
- The coordinator owns HEAD and the generation.
- Workers own nothing durable. They are stateless functions.
- The store owns immutable objects.

**Simplifications that follow from determinism** [Inf]:
- Duplicate execution of a shard (a zombie or a retry) produces the *same bytes*, so writes are idempotent by content address.
- "Replay" means recomputing from the last committed HEAD. With commit-every-step (E5: 74 ms per 64 MiB on ext4), at most one step is replayed. To exercise R2 across replays, the harness should also run commit-every-N.

**Excluded from v1:**
- Ring all-reduce. A parameter-server reduction through files is enough to prove R1–R4. Add a ring later; E6 showed a fixed-point ring is bitwise.
- Autodiff. Write the backward pass by hand for about 6 ops.
- bf16.
- GPU.

---

## 5. Source-code and implementation findings

- `m2_canon_kernels/src/main.rs`:
  - `gemm` threads over row chunks (`chunks_mut`) and walks K blocks in order.
  - `tile_avx2` is a 4×16 FMA tile that loads C into its accumulators. This preserves the chain across K blocks.
  - Leftover rows and columns use scalar `mul_add` in the same chain. This shows kernels can be **mixed inside one GEMM** without changing bits.
  - `sum` uses fixed 4096-element blocks, 8 lanes and a pairwise tree.
  - The test asserts 0 failures plus a non-zero negative control.
- `m1_openblas_variance.py` asserts that numpy is linked to OpenBLAS. This guards against repeating Einstein's mistake.
- Guarantees:
  - Invariance is enforced **by construction** for the axes tested: threads, scalar vs AVX2, tiles, batch.
  - It is *not* tested across machines, OSes, ARM or AVX-512 (none available here). [gap]

---

## 6. Production engineering (prototype scope)

**Performance, M2 vs OpenBLAS 0.3.29, GFLOP/s** [Exec, 5 reps, laptop, noisy, hybrid P/E cores]:

| shape (m×k×n) | canon 1T | OpenBLAS 1T | ratio | canon 14T | OpenBLAS 14T |
|---|---|---|---|---|---|
| 1024×1024×1024 | 22.6 | 30.4 | 0.74 | 43.8 | 82.8 |
| 256×4096×4096 | 10.8 | 29.4 | 0.37 | 7.8 | 20.4 |
| 4096×512×64 | 19.1 | 22.6 | 0.85 | 33.7 | 7.9 |
| 64×4096×256 | 14.0 | 38.1 | 0.37 | 3.3 | 0.8 |

Reading:
- The canon kernel does no B packing, so on large-K shapes it streams B from memory. Packing does not change the order, so it is pure upside. The target ≥0.7× OpenBLAS at 1 thread is unverified.
- Both libraries scale badly to 14 threads on this laptop. Benchmarks should pin to the P-cores and use ≤4 threads.

**Observability:**
- Per-step manifest with per-shard gradient hashes (Theseus schema v0).
- On mismatch, bisect (Verde-style) step → shard → op to find the first divergent operator.

---

## 7. Design trade-offs and alternatives

| Option | Meets R2 (threads/kernel/W)? | Cost | Verdict |
|---|---|---|---|
| **B0** PyTorch CPU + `use_deterministic_algorithms`, fixed threads | Same config only. Thread or kernel switches untested for MKL/oneDNN, likely fail like M1 | lowest effort | Baseline for the cost chart; fails the demo |
| **B1** NumPy/OpenBLAS pinned to 1 thread and 1 coretype | Same CPU family and 1 thread only (M1) | low | Rejected: can't switch kernels; batch variance at M ≤ 8 |
| **B2** Own Rust kernels, sequential-K spec (M2) | Yes for the tested axes | ~0.4–0.9× BLAS naive; packing should improve it | **Recommended** |
| **B3** Order-independent exact/fixed-point accumulation everywhere | Yes, for any order | higher; unmeasured on CPU | Use only for the cross-worker reduce (E6) |
| **B4** Use Gensyn REE/RepOps | Yes per their docs | Compiled operators proprietary (REE Binary License) | Rejected for an open, inspectable spec; cite as the main rival |

---

## 8. Failure modes (prioritized)

| # | Trigger | Mechanism | Symptom | Detection | Mitigation |
|---|---|---|---|---|---|
| 1 | Someone calls `f32::exp` or a dependency's math | libm differs by platform | Hash differs only on another OS or machine | Cross-machine CI hash; clippy ban | Own transcendentals |
| 2 | Microbatch split inside a logical shard | Changes the K-chain of dW (E7: 68–69% of elements) | Hash differs when memory pressure changes the microbatch | Spec test: shard grad vs reference | Shard = atomic unit; fixed microbatch per shard |
| 3 | kill -9 during an object write | Torn file | Load error or wrong bytes | Hash on read | tmp + fsync + rename + dirfsync; content address |
| 4 | Zombie worker from generation g−1 | Stale gradient | Silent wrong step | Generation tag in the object key; reducer rejects stale objects (E3 `no_fence` detected) | Fencing |
| 5 | Coordinator killed between writing `S_{t+1}` and CAS | Orphan object | None (HEAD still points to t) | Garbage collection of unreachable objects | Single commit point |
| 6 | W does not divide L | Uneven shard map; still correct but uneven load | Slow | Plan validation | Require W ∣ L |
| 7 | Kernel bug only in an edge tile | Scalar and AVX2 differ at sizes not divisible by 4×16 | Hash differs at odd sizes | Property tests across sizes on tile boundaries | Differential test against the spec reference |
| 8 | FTZ/DAZ set by a linked library | Subnormals flushed | Rare bit differences | Assert MXCSR every step | Refuse to run |
| 9 | Disk full during commit | Partial write | Commit fails | Error propagated | HEAD unchanged; retry after GC |

Residual risk: equality across ISAs (ARM NEON, AVX-512) is untested. It is expected to hold if FMA is used everywhere and transcendentals are owned. [Inf]

---

## 9. Recommended architecture: contracts [Rec]

- **Kernel spec v0 (Einstein):**
  - GEMM: an fp32 sequential FMA chain over K, starting at +0.
  - SUM: 4096-element blocks, 8 lanes and a pairwise tree.
  - exp/log: Einstein's own polynomials (spec includes coefficients).
  - IEEE subnormals; no FTZ.
  - Each kernel id (scalar, avx2, …) must equal `*_ref` bitwise across a size sweep.
- **Step spec (Theseus):** S_{t+1} = adam(S_t, tree_L(grad(S_t, data(seed, t, s)) for s < L)). W ∣ L. Cursors are in samples.
- **Invariants:**
  - I1: HEAD changes only by CAS.
  - I2: Objects are immutable and content-addressed.
  - I3: The reducer accepts only objects tagged with the current generation and exactly one per shard.
  - I4: For any history, H(final) = H(golden).
- Must-have: I1–I4, own transcendentals, the chaos harness. Optional: ring all-reduce, autodiff, bf16, AVX-512/NEON kernels.

---

## 10. Roadmap (user's order, plus gates)

| Stage | Build | Acceptance | Risk reduced |
|---|---|---|---|
| S1 Math engine (2–4 wk) | M2 → crate: packed GEMM (both transpose variants needed by backward), sum, softmax, RMSNorm, own exp/log, Adam | Bitwise vs `*_ref` across sizes 1..300 plus the 11 shapes × threads × kernels; ≥0.7× OpenBLAS at 1 thread on 1024³ | Engine cost; libm leak |
| S2 Single-process GPT (2–3 wk) | Tiny GPT (≈1–5M params), hand-written backward, Philox data | Gradient check vs finite differences; same hash across threads {1,2,4} × kernels {scalar, avx2}; loss decreases | Backward-pass order bugs |
| S3 Many workers (3–4 wk) | Coordinator + worker processes, file object store, manifest + CAS, generation fencing | W ∈ {1,2,4,8} → same final hash as W=1 | Logical-shard design |
| S4 Chaos (2–3 wk) | Harness: kill -9 at enumerated fail points (env-var fail points per action) plus random kills; W schedule 4→2→8; kernel switch per worker | 100% of N≥1000 chaos runs = golden hash; negative controls (in-place write, no fence, split shard) are *detected*; cost chart canon vs OpenBLAS vs PyTorch CPU | The real claim |
| Gate | After S4: run the same harness against HF Trainer/torchtitan on CPU (Theseus §14 gate) | ≥3 new bugs (≥1 silent) → paper/blog plus upstream issues | Novelty |

The decision most expensive to reverse is the logical-shard count L and the shard-as-atomic-unit rule. Fix them in S3's spec before writing worker code.

---

## 11. Evidence and references

- M1 output: `research/experiments/m1_output.txt`. M2: `research/experiments/m2_test_output.txt`, `m2_bench_output.txt`. Asm check: §3.4 (rustc 1.99.1, `-O`).
- Einstein F1 source: `einstein/research/REPORT.md` §5.3, and `experiments/blas_inv.py` run under `/usr/bin/python3` (netlib BLAS).
- OPEN-1B, arXiv 2609.17380 (topology-invariant order, elastic resharding, RepOps on x86/ARM/Metal/NVIDIA, ≈5–6.8× slower than stock PyTorch): https://arxiv.org/html/2609.17380v1
- EasyScale, arXiv 2208.14228 / SC'23 (D0–D2 determinism, elastic across GPU count and type): https://arxiv.org/abs/2208.14228
- Verde, arXiv 2502.19405: https://arxiv.org/abs/2502.19405
- Gensyn REE (licence: SDK MIT, operator binaries proprietary): https://github.com/gensyn-ai/ree and https://docs.gensyn.ai/tech
- Bitwise-alignment list (SDCHUNTER OSDI'26, ReplayAudit, SamePath): https://github.com/training-alignment/awesome-bitwise-alignment (secondary source; not read in full)

Limits:
- One machine, AVX2 only, and noisy laptop benchmarks.
- OpenBLAS thread variance is not traced to source lines.
- The EasyScale and SDCHUNTER claims come from abstracts and search summaries only.
- OPEN-1B was searched by keyword, not read in full. A "0 hits for crash" result does not prove they never tested faults.

---

## 12. Research verdict

- **Must understand:** bits = data + arithmetic rules + evaluation tree + input grouping. On CPU, the tree is fixed cheaply by forbidding split-K. The only split that must stay is the cross-worker token axis, and Theseus owns it.
- **Approach:** an Einstein kernel crate as the executable spec, a Theseus runtime as the commit protocol, and a chaos harness with a one-hash oracle as the claim.
- **Why:** M1 shows stock BLAS breaks the oracle. M2 shows a fixed order is achievable and cheap. OPEN-1B and EasyScale already own "bitwise across topology". Nobody visibly owns "bitwise under kill -9 chaos".
- **Biggest trade-off:** a small CPU cost makes the cost chart less dramatic, but honest. The novelty sits in the fault side, not in the math side.
- **Avoid:**
  - claiming bitwise elastic training as new;
  - using libm;
  - splitting shards;
  - ring all-reduce before S4;
  - autodiff before S2 works.
- **Next steps:**
  1. Retract Einstein F1.
  2. Turn M2 into an S1 crate with packing, own exp, and the clippy bans.
  3. Freeze the step spec (L, shard rule, Philox keys) before writing S3.
