# Theseus implementation plan v1 (proposed; nothing starts before approval)

Date: 2026-12-25. Ordered so the highest-risk assumptions fail first. Every milestone has:
- measurable acceptance criteria;
- the negative controls (NC, from `TESTING.md` §6) it must detect;
- an exit artifact committed to the repository.

No durations are given. Earlier estimates in the research report were guesses, and this plan does not rely on them.

Repository layout (proposed):
```
Cargo.toml                (workspace)
crates/theseus-bits/      pure: kernels, model, reduce, optimizer, philox, plan  (lint-banned I/O, time, libm, HashMap)
crates/theseus/           store, coordinator, worker, CLI  (deps: theseus-bits, sha2, serde_json, libc)
tools/                    check.py, oracle_f64.py, chaos.py  (stdlib + numpy)
design/                   this document set
research/                 unchanged history
```

Dependency budget:
- `sha2` for SHA-256;
- `serde_json` (with `serde`) for parsing only; serialization is hand-written to guarantee canonical bytes;
- `libc` for `raise(SIGKILL)` at failpoints and for the MXCSR fallback if `_mm_getcsr` is unavailable.

Nothing else without a recorded reason.

---

## M0: Contract freeze and skeleton

**Objective.** Approve SPEC v1 and make its lint rules executable.

**Affected components.** Workspace, CI script (`tools/ci.sh`).

**Deliverables.**
- The workspace builds for `x86-64-v3`.
- The `theseus-bits` crate has `clippy.toml` with `disallowed-methods` and `disallowed-types` (SPEC §4).
- A CI grep bans `unsafe` outside `crates/theseus-bits/src/avx2/` and `std::fs`/`std::time`/`std::env` inside bits.

**Acceptance.**
1. `tools/ci.sh` passes on an empty skeleton.
2. **NC (lint)**: a scratch commit adding `x.exp()` in bits fails CI. So do `HashMap::new()` in bits and `unsafe {}` in `crates/theseus`. All three are detected.

**Exit artifact.** SPEC v1 marked "approved" with the date.

---

## M1: Bits crate for the slice

**Objective.** Every numeric primitive the slice needs, bitwise across variants.

**Components.** theseus-bits: DOT/GEMM NN, NT and TN (port M2, add layouts); SUM8; PAIR; CHAIN; exp and log (port F1 verbatim); tanh; softmax-CE fwd/bwd; MLP fwd/bwd per shard; reduce; clip; LR; AdamW; Philox-4x32-10; Feistel; `plan(R, t)`. Each has `*_ref`, `scalar` and `avx2` where SIMD applies.

**Contracts fixed.** SPEC §4–5 (numeric and data spec).

**Acceptance (all automated in `cargo test`):**
1. Differential tests `*_ref ≡ scalar ≡ avx2` over the full L-bits sweep (`TESTING.md` §2): 0 mismatches.
2. F1 exhaustive rerun through the ported code: 0 mismatches. Max error within 0.94 ULP (exp) and 2.85 ULP (log).
3. Philox known-answer vectors from Random123 all pass.
4. Feistel is a bijection on [0, N) for N ∈ {1, 2, 3, 4000, 4095, 4096, 4097}.
5. `shard_grad(S, D_R(t)[s])` is identical across threads {1, 2, 3, 4, 8} and both kernels for 20 random (S, t, s).
6. A Python reimplementation of `plan` (the first piece of `check.py`) matches Rust sample ids for t ∈ [0, 300).
7. **NC-6** (split-K) and **NC-15** (shard split) are detected by test 5. **NC-7** (libm exp) is detected by test 2.

**Outcome.** A pure `F_R` for the MLP, callable in-process.

---

## M2: Single-process trainer with the real store and oracles

**Objective.** Validate the commit protocol, recovery and the three oracles before any second process exists.

**Components.**
- `crates/theseus`: store, `init`, `run --inprocess` (the coordinator computes every shard itself), recovery, failpoints, `status`, `trace`.
- In-process mode uses the same scratch-gradient path as M3: the coordinator publishes each shard's grad file and reads it back verified, so M3 adds processes without adding a second data path.
- `tools/check.py` and `tools/oracle_f64.py`.

**Dependencies.** M1.

**Contracts fixed.** SPEC §6 (formats) and the store API (`ARCHITECTURE.md` §4.4).

**Acceptance:**
1. **Golden stability.** 3 golden runs (T = 300) give identical head hashes.
2. **Kernel and thread invariance in-process.** Coordinator kernel {scalar, AVX2} × threads {1, 2, 4} = golden.
3. **Learning sanity.** Mean loss at t = 299 is ≤ 0.5× the loss at t = 0.
4. **Math oracle.**
   - O3 on t ∈ {0, 1, 62, 63, 299} within the calibrated tolerance.
   - f64 gradcheck relative error ≤ 1e-6.
   - Record the observed maxima.
5. **Checker.** It passes on the golden store, and the §7 mutation self-test flags 7 of 7 mutations with the required diagnosis.
6. **Rust publish race.** 8 processes × 200 rounds give exactly 1 `Published` per round, and the rest `Identical` (re-verifies F3 H1 for Rust).
7. **Enumerated crashes (init + recovery + step roles).** 100% of failpoints in steps {0, 1, 62, 63, 299} recover to golden. Every failpoint name has been hit.
8. **Syscall-order test** (§4.4) passes.
9. **G9.** Resume with each of B, L, lr, T, seed or dataset changed gives exit 2 (6 of 6).
10. **Corrupt-file tests**: 3 of 3 behave as specified.
11. **NCs detected:** NC-1 (in-place commit), NC-9 (β-power reset), NC-11 (identity check disabled), NC-14 (FTZ, by assert).

**Outcome.** A crash-consistent single-process trainer. Everything after this is about processes.

---

## M3: Multi-process workers (the vertical slice is complete)

**Objective.** Validate the distributed parts: real worker processes, address fencing, messages as hints, elasticity, kernel switch, chaos.

**Components.** Coordinator dispatch, liveness and `control.json`; the worker; the pipe protocol (`ARCHITECTURE.md` §4.2); `tools/chaos.py`.

**Dependencies.** M2.

**Contracts fixed.** The pipe protocol and the scratch grad format (SPEC §6.5).

**Acceptance:**
1. **G1 matrix** (`TESTING.md` §3): 100% of cells equal golden, including W = 12 > L.
2. **The demo on the slice.** In one run:
   - the W schedule 4 → 2 → 8 → 3;
   - all workers switch scalar → AVX2 at t = 150;
   - the coordinator kernel switches at t = 200;
   - a random kill -9 every ~0.5 s (since 2026-12-29, 8 kills at random steps, so the count does not depend on machine speed).

   The head hash equals golden.
3. **Enumerated worker failpoints.** 100% recover to golden.
4. **Random campaign.**
   - N = 300 runs, 100% golden.
   - ≥ 10% of coordinator kills land in the commit window.
5. **Targeted scenarios** (`TESTING.md` §4.3): zombie, message fuzz, two coordinators, lock exclusivity, paused holder. All pass.
6. **Online check works.** In the matrix runs with forced duplicate dispatch (`shard_timeout` = 0 in the inject build), `publish_identical` > 0 and exit 4 never happens.
7. **NCs detected:** NC-3, NC-4, NC-5, NC-8 and NC-10, with the classes of `TESTING.md` §6. NC-2 shows exit 4 with link and silence with rename.
8. **Cost recorded** (not a gate): `commit_ms / step_ms` and recovery time from the logs.

### Gate A: does the architecture hold? Decide after M3, before any GPT work

- **Go.** Every M2 and M3 criterion passes. Without exception, every negative control is detected, and no "unclassified" divergence remains.
- **No-go.** A violation that requires changing the protocol or the bits/plumbing boundary, not merely fixing a bug. In that case, revise ARCHITECTURE.md first: the GPT engine would inherit the flaw.

---

## M4: Power-loss durability (F-power)

**Objective.** Show the v1 protocol keeps a valid committed history at every power cut under the POSIX persistence model, or replace the commit primitive. This assumes A-FS1 (the filesystem honours file and directory fsync); M4 cannot retire A-FS1 itself, which stays an assumption until tested on real hardware.

**Steps.**
1. Confirm LazyFS's metadata model: does it drop unsynced link and rename entries? Read its README, then run a direct probe:
   - link without a directory fsync, then `clear-cache`;
   - the link must be able to vanish.
2. Run under LazyFS if it qualifies. Otherwise build the strace-based crash-state enumerator (`TESTING.md` §5).

**Acceptance:**
1. The tool shows it can lose an unsynced directory entry (probe). Without that, the tool is not trusted.
2. v1 protocol: 0 violations over every enumerated power-cut point of steps {0, 1, 62}.
3. **NC-12, NC-13 and NC-16** are detected.

**Failure branch.** If v1 fails and the fix is not a missing fsync, switch the commit primitive to SQLite (ARCHITECTURE D1 fallback) and re-run M2.7 and M4.

---

## M5: GPT engine

**Objective.** The real workload on the validated architecture.

**Components (bits only; the runtime is unchanged except the model config).**
- Token and position embedding gather, plus the backward scatter-add, accumulated in token-position order inside a shard.
- RMSNorm (SUM8, sqrt and a true division; no rsqrt).
- Causal multi-head attention with the mask by loop bounds.
- GELU-tanh.
- CE over the vocabulary.
- A tied head.
- Packed GEMM for performance. Packing does not change order.
- Optional f64 reference kernels for the f64 classifier.

**Acceptance:**
1. L-bits differential for every new op: 0 mismatches.
2. A gradcheck per op, and O3 against a PyTorch f64 forward/backward of the same S_t and batch, within the calibrated tolerance.
   - M5a: PyTorch is not installed. O3 is `tools/oracle_gpt.py`, an independent NumPy f64 forward/backward with a finite-difference gradcheck; read "PyTorch f64" here and in item 5 as that.
3. A tiny GPT (1–5M params, a byte-level or tiny-BPE pre-tokenized dataset, T_ctx = 128) trains:
   - loss decreases;
   - the M3 matrix passes on a reduced grid (W ∈ {1, 3, 8}, both kernels);
   - a 100-run random campaign gives 100% golden.
4. Performance is measured, not gated. Target: ≥ 0.7× OpenBLAS single-thread on 1024³ (unverified in the research; record the actual number).
5. **NC:** causal mask off by one, so position i attends to i+1. Detected by:
   - O3 against PyTorch (semantic);
   - a future-token test: perturb token i+1 and require that the logits at positions ≤ i are bitwise unchanged.

   A −∞-plus-clamped-exp mask is *not* a usable control: its leak (~1.6e-38) is far below any tolerance. That is why the spec bans it by construction rather than by test.

---

## M6: Demo, comparisons and optional extensions

**Required:**
1. The full demo on the GPT: train across processes, random kill -9, W 4 → 2 → 8, kernel switch partway, final weights identical. N = 1,000 runs, 100% golden. Report the 95% bound.
2. A cost-of-exactness chart (`TESTING.md` §8).

**Optional (each needs its own approval):**
- dual execution (contain F-value before commit);
- head-object repair from a retained ancestor;
- the research §14.5 gate: run the same harness against HF Trainer, torchtitan and TorchFT on CPU;
- commit cadence k > 1;
- a musl cross-libm run for NC-7.

**Results (2026-12-26; required items only). The GPT campaign and fault runs were repeated on 2026-12-29 after `tools/gpt_corpus.bin` changed; their numbers below are from the repeat.**

1. **Demo campaign, `python3 tools/m6.py` (resumable; records in `target/m6/results.jsonl`): 1000/1000 golden.**
   - Each run: 4 worker processes, W 4 → 2 → 8 after steps 7 and 16, scalar → AVX2 after step 20, 3 runs at a time. Golden head `9935e521…`, `check.py` OK.
   - 95% upper bound on the per-run failure probability, under this fault mix: **0.002991** (Clopper-Pearson one-sided, `1 - 0.05^(1/1000)`; rule of three 0.0030).
   - `kill -9` delivered: 3901 worker, 2231 coordinator (305 of them together with all workers); 614 SIGSTOP/CONT. 465 of 2231 coordinator kills (20.8%) landed in the commit window.
   - All 1000 runs had both a worker and a coordinator kill. 16 planned events were not delivered (the run finished first).
   - Fault mix: the M5b campaign's 1 to 5 events, plus one worker and one coordinator kill. Events are placed by step, not by wall time, and every run takes the schedule (M5b: half).
   - About 3 h of run time on a shared laptop (10600 s at 3 runs at a time, median 1-minute load 11.7).
2. **Cost of exactness: `design/cost_of_exactness.html`, `tools/cost.py`, raw numbers in `research/results/cost_of_exactness.json`.**
   - Commit is 8% to 40% of step time (median per variant), 75 to 275 ms. It is disk-bound and varies by several times between sessions.
   - Packed GEMM: 50.6 GFLOP/s against 53.7 for OpenBLAS 0.3.23 on one thread (0.94). OpenBLAS was forced to its AVX2 kernels; its auto-detection picks SSE ones on this CPU. The M5b ratio was against netlib reference BLAS and is superseded.
   - `cost_of_exactness_fixed_order.json` is a first pass in a fixed config order; its commit times disagree with the second pass and are not used.
   - Both cost files were measured with the earlier corpus, so their `golden` field names that run's head. The model and tensor shapes are the same.
   - Missing from TESTING §8: PyTorch CPU (not installed); a whole training step on OpenBLAS or PyTorch. Not built: commit every k > 1, relaxed kernels.

---

**Results (2026-12-29; optional items, all approved).**

- **Cadence, dual execution, repair:** SPEC 6b. MLP and GPT golden heads unchanged for k in {1, 8, 32}, with and without dual execution.
- **GPT faults:** 255 crash points and a 30-run kill campaign (k = 8, dual execution) all reached golden; only 1 of 34 coordinator kills landed in the commit window. Power-loss enumeration at k = 1 and 8 found 0 violations, on a thinned set of cuts.
- **musl (NC-7):** golden heads reproduced under musl; musl is not a libm detector (TESTING 7b).
- **Framework comparison:** `research/results/comparison.md`. Two silent findings without a known upstream report, below the research bar of three.

## Readiness checklist before M1 starts

| Item | Status |
|---|---|
| SPEC v1 approved | Approved 2026-12-25 |
| Architecture approved | Approved 2026-12-25 |
| Open decisions OD-1, OD-2 | Decided 2026-12-25: Python checker; scratch in the run directory |
| Toolchain: Rust 1.99.1, Python 3.12.3, numpy in venv | Present [Verified] |
| LazyFS | Not installed (needed only at M4) |

## Open decisions (they affect architecture; everything else is routine)

- **OD-1: Python tools as independent checkers.** The design keeps `tools/` in Python for independence. If you would rather have a single-language codebase, the checker becomes a separate Rust crate that is **forbidden** from depending on `theseus-bits` or `theseus`. That keeps independence, at the cost of re-implementing Philox and the formats a third time. Recommendation: Python.
- **OD-2: Scratch location.** The default is the run directory on ext4, never fsynced. The alternative is `/dev/shm` (tmpfs). This affects only performance, and the hash check makes both safe. Recommendation: the run directory for the slice; measure at M5.
