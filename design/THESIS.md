# Theseus thesis

Date: 2026-12-25. One page. The reasons behind each point are in `WHY.md`; the contract is in `SPEC.md`.

## The claim

**A training step can be made a transaction whose correctness is checked by one hash.**

Theseus is a CPU training runtime with two properties:
- **Crash consistency.** Under kill -9 of any process at any instruction, under paused zombies and lost or duplicated messages, under changes of worker count, and under kernel switches mid-run, the committed history is always a byte-exact prefix of one canonical history.
- **One-hash verification.** Any execution can be verified by comparing a single SHA-256 against a golden run.

## Why the claim is non-trivial

Real training stacks keep hitting the same six root causes of silent resume bugs (research §14.2: 16 issues in 7 stacks in 2026, and two of them reproduced in HF Trainer here):
- C1: in-place overwrite;
- C2: uncaptured state;
- C3: physical cursors;
- C4: non-atomic group transitions;
- C5: no logical history;
- C6: no integrity check.

They all stem from training state that is spread across many owners with no transaction boundary. Numeric noise then hides the bugs: when results "differ slightly" after a resume, nobody can tell a bug from floating point. Theseus removes the noise by construction, so every difference *is* a bug.

## The idea in four rules

1. **Logical, not physical.** Everything that sets a bit is a function of the run identity R and the step t:
   - the data order (stream positions);
   - the logical shards;
   - the reduction tree;
   - every arithmetic operation, in a fixed order;
   - the RNG (counter-based).

   Worker count, threads, kernel variant and timing are physical and provably cannot reach a bit.
2. **Immutable, content-addressed, publish-once.** No file is ever modified after its name exists. A step becomes real at exactly one syscall: `link(2)` of its commit record.
3. **Addresses are fences.** A gradient's address is the hash of the commit it was computed from. Stale work cannot be named by a current reader, so no generation numbers or leases are needed.
4. **The record is the oracle.** Commit records hold only logical values, so they are byte-identical across all physical executions. One hash of the head covers the whole history, and a duplicate execution that produces different bytes is caught at publish time.

## What is new and what is not

| Not claimed as new (prior art) | Claimed (not found in the sources read; still to be proven by building it) |
|---|---|
| Bitwise training across topology and hardware (OPEN-1B, EasyScale) | Crash consistency of a *distributed* training step specified as a contract (G1–G9) and **tested by exhaustive fault injection** with a one-hash oracle |
| Deterministic kernels (RepOps, ReproBLAS, our M2) | Address-as-fence (`(commit_hash, s)`) and publish-once byte compare as a training-runtime protocol |
| Atomic checkpoint by rename-last (DCP, many) | Negative controls proving the harness detects each known bug class (C1–C6, mean/order bugs) |
| Calvin-style determinism replacing 2PC | A measured cost of exactness on CPU: commit overhead and kernel slowdown versus OpenBLAS and PyTorch |

Honest positioning: Theseus does the fault side that the bitwise-reproducibility work does not test. OPEN-1B's paper has 0 hits for "crash", "torn", "atomic" or "fault injection" (merge study §1, by keyword search, which is not proof of absence).

## Testable hypotheses (each has a milestone)

| ID | Hypothesis | Refuted if | Milestone |
|---|---|---|---|
| H-A | The commit protocol (D1) keeps G1/G3/G6 under every F-crash point | Any enumerated or random crash gives a non-golden head | M2, M3 |
| H-B | The bits crate makes F_R invariant to W, threads, kernel and W schedule | Any matrix cell differs | M3 (slice), M5 (GPT) |
| H-C | Address fencing plus messages-as-hints contain F-pause and F-msg | Zombie, fuzz or two-coordinator tests diverge | M3 |
| H-D | The harness detects every known bug class | Any negative control passes undetected | M1–M4 |
| H-E | Exactness is cheap on CPU: commit overhead < 5% of a GPT step and kernel cost ≥ 0.7× OpenBLAS | Measured worse | M5, M6 (reported either way) |
| H-F | The protocol is also power-loss safe on ext4 | The F-power enumeration finds a violation | M4 |

## Kill criteria

- **Stop or redesign** if Gate A (after M3) fails structurally.
- **Narrow the claim** if H-F fails and SQLite cannot rescue it: then "process-crash consistent" is the honest claim.
- **H-E is reported, never hidden.** A slow result is still a result.

## Results (2026-12-26)

| ID | Outcome | Evidence and limits |
|---|---|---|
| H-A | Supported | M6: 1000/1000 golden under 6132 `kill -9` (per-run failure < 0.0030 at 95%, for that fault mix). M2: 432/432 enumerated crash points |
| H-B | Supported | M3 and M5 matrices golden; M6: 1000/1000 with W 4 → 2 → 8 and scalar → AVX2 |
| H-C | Supported | `chaos.py targeted` re-run at M6 (zombie, paused holder, fuzz, two coordinators); 614 worker SIGSTOP/CONT in the campaign |
| H-D | Supported | `chaos.py nc` re-run at M6: NC-1 to 5, 8 to 11 and 14 detected. NC-6, 7, 12, 13, 15, 16 not re-run since their milestones |
| H-E | **Refuted for commit overhead; supported for GEMM** | Commit 8% to 40% of a GPT step, above the 5% limit, on one laptop disk; the same configuration ranged 43 to over 400 ms per commit and the cause is not found, so the size of the gap is uncertain (M5b measured 47 ms, about 7%). GEMM 0.94 × OpenBLAS (limit 0.7). No whole-step comparison |
| H-F | Supported within the M4 model | 0 violations at steps 0, 1, 62 (M4; `ci.sh` re-ran the quick set at M6); `tmp/` and `scratch/` contents are sampled |

Update 2026-12-29: with `--snapshot-every 8` the commit share of a GPT step fell from 10.7% to 4.1% (medians of 5 repetitions, 4 AVX2 workers, loaded laptop; the upper quartile at k = 8 is 5.6%). H-E is still refuted at k = 1 and roughly met at k of 8 or more.

No kill criterion is triggered. H-E is reported, as the criteria require.

## Not the goal

Theseus is not:
- a production GPU runtime;
- a replacement for torchtitan, TorchFT or DCP;
- a source of Byzantine tolerance or model-quality claims;
- multi-host in V1.
