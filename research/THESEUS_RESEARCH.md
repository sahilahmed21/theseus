# Theseus: engineering research report

Date: 2026-12-24. Status: research phase. The repository held only `README.md` and `assets/icon.svg` before this work. Everything under "Recommended architecture" is a proposal. It is not existing behavior.

Evidence labels used below:

- **[Doc]**: documented fact from a paper or official docs.
- **[Code]**: source-code observation, with file and line.
- **[Tested]**: experiment I ran here. The command and output are in `research/experiments/`.
- **[Analytic]**: derived by reasoning or arithmetic, not run.
- **[Inference]**: engineering judgment.

---

## 1. Executive summary

**The decision.** Should Theseus be built, and what is the smallest core that is still a real research contribution?

**Verdict.** Build it, but change what it claims. The pitch rests on two ideas: an independent history checker, and bitwise-reproducible distributed training. Recent work already covers both. That work assumes a fault-free run, or a stop-and-restart run with a fixed data mixture.

- OPEN-1B (Gensyn, Sep 2026) replays any single step of a distributed run, on one device, with bitwise certainty. Many independent auditors each check some steps. [Doc]
- Zephon (Oct 2026) and OPEN-1B both define the data stream independently of world size. [Doc]
- Decoupled DiLoCo records an event tape of quorum decisions and replays it bitwise. [Doc]

None of the systems inspected does all four of the following at once:

1. Survive live membership changes without a restart.
2. Commit each step crash-consistently, naming its exact logical batch.
3. Apply curriculum changes driven by model feedback during the run.
4. Check the run independently while crashes happen.

TorchFT handles (1). Its source states that its data sampler is "inherently lossy" (`torchft/data.py`). Its commit is a vote taken before an in-memory, non-atomic `optimizer.step()`.

**The reframed research question.** Can a training runtime that tolerates live failures, membership changes and curriculum changes expose a committed history? The history must let a checker with no knowledge of orchestration verify that the distributed execution matches the sequential specification `S_{t+1} = F(S_t, B_t, R_t)`. And what does each guarantee level cost?

**The core design principle** (validated below). Every nondeterministic input to a step must be one of two things:

- (a) a pure function of committed data: a counter-based RNG keyed by (seed, step, logical shard); a fixed set of logical data shards; a canonical reduction tree.
- (b) an entry in the commit log: policy changes, membership generations, participant sets.

This is state-machine replication. The manifest chain is the "tape". Recovery is ARIES-style: a physical snapshot plus a logical redo log.

**Key findings** (details in §3–§8):

| # | Finding | Evidence |
|---|---|---|
| F1 | A float32 ring all-reduce changes 62–71% of gradient elements bitwise when the world size changes (W=2..16). A fixed binary tree over 16 logical shards changes 0%. *Round 2 correction:* a ring over **fixed-point int64** (pre-rounded to a global grid) is also bitwise invariant, to W, to ring start and to any shard permutation (16/16 variants). It was also more accurate in this test. See §13.3. | [Tested] E1, E6 |
| F2 | In the non-convex MLP, small reduction-order differences are **amplified**, not bounded. Relative parameter difference grows from 4.2e-9 at step 1 to 5.8e-4 at step 400, with 99.97% of parameters different. *Round 2 nuance:* a convex model stayed at ~2e-7 over 1,500 steps (E8). Amplification is a property of non-convex training. For deep nets, an end-of-run "bounded numerical difference" guarantee is meaningless. Only a **per-step** bound, checked from committed snapshots, can be verified. | [Tested] E1, E8 |
| F3 | Dense Adam changes 99.99–100% of (params, m, v) elements every step. Byte-level incremental checkpoints save nothing. Durability should come from a logical redo log (~431 B per step in the prototype) plus periodic full snapshots. | [Tested] E1, E3 |
| F4 | With versioned shards, a manifest and an atomic HEAD swap, the protocol passed all 112 crash points, plus a stale zombie-worker message, a duplicate message, and an elastic run (W 4→2→8→1). The elastic run was bitwise equal to the W=1 run. In-place shard updates failed 50 of 112 crash points. The checker caught every injected bug and localized it to a step plus either a logical data shard or an optimizer shard. | [Tested] E3 |
| F5 | For curricula, the "simplest baseline" (per-source queues plus a just-in-time plan) removes the prefetch-depth lag. Lag becomes the plan-ahead depth k, independent of I/O prefetch. Planning a 1M-token batch took 33.8 ms in pure Python. Recovery state is 3 cursors plus 1 carry tuple, bitwise-exact on a crash at every step. The effective boundary is exact. | [Tested] E4 |
| F6 | Making bin packing stateless by flushing open bins every step costs 0.34% padding, versus 0.04% when flushing every 8 steps (synthetic lengths). | [Tested] E4 |
| F7 | A durable 4 KiB manifest commit (write, fsync, rename, directory fsync) costs a median 2.0 ms on this ext4 machine. A 64 MiB shard costs 74 ms (~900 MB/s). | [Tested] E5 |
| F8 | TorchFT's AVG divides by the number of *participating* replica groups (`manager.py:504-505`). When a group drops, the effective global batch shrinks and its samples are never revisited. Its history is "some subset of the data". It is not a defined logical batch sequence. | [Code] |

**Recommendation.** Build a CPU-only prototype in five parts:

- a deterministic step function over a fixed set of logical shards;
- a deterministic reduction: either a canonical all-to-all reduce-scatter with a fixed tree, or a ring over fixed-point integers (§13.3). A plain float ring all-reduce is incompatible with elastic bitwise determinism;
- a ZeRO-1 style sharded Adam with copy-on-write versions;
- a manifest chain with generation fencing;
- a per-step, orchestration-free checker.

Treat the curriculum just-in-time plan as the default. Build speculative invalidation only if a model-in-the-loop selection stage proves too expensive to plan just in time.

**Principal risks:**

- scope: the original 11-item "build from scratch" list is too big;
- the checker is not independent of the math kernels `F`;
- CPU kernel determinism: tested in round 2 (E7). With OpenBLAS, it fails across thread counts and across CPU kernel families. Threads and kernel arch must be pinned, or the project must own its kernels (§13.3);
- OPEN-1B and Zephon move fast in the same space.

---

## 2. Problem definition and current state

### 2.1 Requirements extracted from the brief

Functional:

- R1 Every committed step t has a durable record: the identities of B_t, the RNG keys behind R_t, the policy version, the membership generation, and the state hashes.
- R2 After any crash, the visible state equals a committed S_t. It is never a mix of versions.
- R3 Stale contributions from an older generation are rejected. A duplicate message produces no duplicate logical contribution.
- R4 Changing the worker count preserves the logical batch history.
- R5 An interrupted checkpoint leaves the last complete one available.
- R6 A curriculum change records its exact effective boundary.
- R7 An independent checker verifies R1–R6 and localizes a divergence to a step, an optimizer shard, a logical data shard, or an RNG stream.

Non-functional:

- Cost: ₹0 mandatory, CPU only, so small models.
- Measurement: the cost of each guarantee level must be measured (commit overhead, recovery time, memory).

### 2.2 Guarantee levels (made precise)

The brief names three levels. Here they are as checkable predicates.

| Level | Predicate the checker evaluates | What it needs |
|---|---|---|
| **L0** logical-sample equivalence | The committed history `H = [(t, ids(B_t), policy_v, gen_t)]` matches the plan function: each logical sample appears exactly where the plan puts it, with no duplicates or omissions within an epoch. Every recovered state corresponds to a prefix of H. | Manifests only. No numerics. |
| **L1** bounded per-step numerics | `‖S_{t+1} − F(S_t, B_t, R_t)‖ ≤ ε_t` for each checked step, where S_t and S_{t+1} are *committed snapshots*. | A snapshot at both ends of each checked step. F2 shows that replaying from genesis cannot bound the error, so verification granularity equals snapshot granularity. |
| **L2** bitwise | `hash(S_{t+1}) = hash(F(S_t, B_t, R_t))` for every t. Replay from any snapshot reproduces every later hash. | A canonical reduction order, deterministic kernels and counter-based RNG. Any step can then be spot-checked (OPEN-1B style). |

[Inference] L2 implies L1 implies L0 for the steps that are checked. On a CPU prototype, L2 is cheap and should be the default. On GPUs it is expensive. OPEN-1B reports its reproducible bf16 kernels at 3.3% MFU on one node, against 40.5% for stock PyTorch, a 12.2× gap. Int8 quantization-aware training narrows that to about 5× at six nodes. [Doc, OPEN-1B runtime-overhead section and App. B] For a GPU follow-up, the realistic claims are therefore L0 plus L1.

### 2.3 Assumptions that change the design

- A1 The global batch size and the logical shard count L stay fixed for the whole run. W must divide L. Zephon and MosaicML Streaming impose the same constraint. [Doc]
- A2 The optimizer is elementwise (Adam or AdamW). Global-norm clipping, LAMB or Shampoo/Muon add cross-shard reductions. Those need a canonical order too. [Analytic]
- A3 The durable store gives atomic single-object put and atomic rename or CAS. Local ext4 with fsync, then rename, then directory fsync gives this. [Inference, E5]
- A4 There is a single coordinator with a durable log. Consensus is out of scope for the prototype. TorchFT's Lighthouse is also a single logical service. [Inference]

---

## 3. Fundamentals: why the problem is hard, from first principles

1. **A training step is a transaction over distributed state.** Its read set is S_t plus B_t plus R_t. Its write set is S_{t+1}, sharded across optimizer owners. Atomicity requires that no observer ever sees some shards at t and others at t+1. E3's `inplace` variant shows how easily this breaks. With one owner per shard writing in place, any crash between the first and last shard write leaves a mixed state. Recovery then trains on it silently: 50 of 112 crash points failed.

2. **Determinism is a property of the inputs, not the code.** F is deterministic only if every input is pinned. Unpinned inputs in real systems:
   - reduction order, which depends on world size, algorithm and topology (F1);
   - the data order, which depends on rank striping, prefetch and worker RNGs;
   - the RNG state, when it is stateful per rank;
   - which replicas participated (TorchFT AVG over participants);
   - when a curriculum change landed.

   There are only two ways to pin an input: make it a pure function of committed values, or log it. Decoupled DiLoCo's tape logs participant subsets and token weightings, and that is enough for bitwise replay. [Doc, §E.1]

3. **Floating-point non-associativity makes "bounded difference" non-compositional.** Training is a chaotic map. A 1-ULP perturbation at step 1 reaches 5.8e-4 relative difference by step 400 in a 19k-parameter MLP (F2). So L1 cannot be checked from genesis. It can only be checked step by step from committed snapshots.

4. **Dense optimizers defeat physical incremental logging.** Adam rewrites every element of p, m and v every step (F3). The DBMS analogy holds, but the cheap log is *logical*: the step inputs (batch IDs, RNG keys, policy version), not byte deltas. Redo is recomputation, so recovery time equals (steps since snapshot) × (step time). ARIES chooses physiological logging for the same reason: log what is cheap to record, and replay it.

5. **Sample identity breaks under n-to-m transforms.** Tokenize, pack and mix pipelines turn n documents into m sequences. "Batch k" then has no index-based identity. Zephon names this the core difficulty of stateful pipelines. [Doc, Zephon abstract] With concat-and-chunk packing, the state reduces to per-source cursors plus one (source, doc, offset) carry tuple, which is trivially checkpointable (E4).

---

## 4. Architecture and end-to-end data flow (prototype as built in E3)

This is a traced operation from `research/experiments/e3_commit_protocol.py`, `Runtime.step`. Each numbered action is a crash point.

```
step t (generation g):
  load HEAD -> manifest/t -> shard objects            (recovery path is the same code)
  W = width(t); logical shards 0..L-1 assigned contiguously to workers
  [act] worker w: grad_l = ∇ on B_t[l], with R_t[l] from Philox(seed, t, l)
        send (g, t, l, grad_l)
  [act] reducer: drop gen!=g or step!=t (fencing); drop repeated l (dedupe)
        require all l in 0..L-1 present, else no commit
        gsum = fixed binary tree over l = 0..L-1    (independent of W)
  [act]xK owner k: (p,m,v)_k^{t+1} = Adam(slice k)  -> put shard/k/{t+1}/g{g} (new object)
  [act] coordinator: put manifest/{t+1} = {shard keys, shard hashes, per-l grad hashes,
                                          policy log, gen, W}
  [act] COMMIT POINT: CAS HEAD t -> t+1
crash anywhere: volatile state lost; gen += 1; restart from HEAD. Orphan objects are garbage.
```

State ownership:

- The coordinator owns HEAD and the manifests.
- Shard owner k owns object `shard/k/*`. Objects are immutable once written.
- Workers own nothing durable.

The checker (`check()`) reads only `store` and the run constants. It never sees the generation, W, the inbox or the fencing logic.

---

## 5. Source-code and implementation findings

### 5.1 TorchFT (`pytorch/torchft`, commit `85fbd2f`, 2026-12-22)

Paths are relative to the torchft repository root. [Code]

- `torchft/optim.py:53-56`: `OptimizerWrapper.step()` runs `if self.manager.should_commit(): self.optim.step()`. The commit decision is made **before** the optimizer mutates state in memory. Nothing makes the mutation itself atomic. A crash inside `optim.step()` kills the replica group, which then heals from a peer.
- `torchft/manager.py:965-1064`: `should_commit` synchronizes, collects process-group errors, applies a pending healed state dict, and votes `enough_replicas and errored is None`. On success it increments `_step` and adds `num_participants()` to `_batches_committed` (`:1049-1051`). The batch *count* is recorded. The batch *identity* is not.
- `src/manager.rs:451-510`: the vote is an AND within one replica group, and it also requires that all workers voted for the same step. The docstring at `manager.py:977` adds: "Different replica groups may return different values." Commit is per replica group. It is not global.
- `torchft/manager.py:461-505`: non-participating replicas zero their gradient. AVG becomes SUM, then a division by `num_participants`. The effective global batch therefore changes with membership.
- `src/manager.rs:531-667`: the quorum computes `max_step`. Replicas behind it heal from an up-to-date peer through a live checkpoint transport. Durability against failure of the *whole* job is outside this protocol.
- `torchft/data.py` docstring: "This sampler is inherently lossy when used with torchft. torchft occasionally drops batches on rejoining and if a replica group is down that group examples will never be used."

**What this means for Theseus.** TorchFT gives availability: the job keeps training. It does not give a defined logical history (L0). Theseus can reuse the quorum and heal-from-peer idea. It must add batch identity, global (not per-group) commit, and deterministic participant handling. Theseus also needs a rule for a missing worker. In E3 the step waits until every logical shard l is present and never re-weights. Another surviving worker recomputes the missing shards.

### 5.2 PyTorch DCP (`torch/distributed/checkpoint/filesystem.py`, `main`, fetched 2026-12-24)

- `finish()` at `:765-801` writes `.metadata.tmp`, optionally fsyncs it (`sync_files`), deletes any existing `.metadata`, then renames. [Code]
- The metadata file is the commit marker: metadata last. The parent directory is not fsynced after the rename. If the same `checkpoint_id` directory is reused, a crash between `rm_file` (`:799`) and `rename` (`:801`) leaves no metadata. Shard files reuse names, so the previous checkpoint is also overwritten in place. [Code, then Inference]
- R5 ("the last complete checkpoint remains available") therefore holds only if every checkpoint goes to a **fresh directory**. This is a usage convention. DCP does not enforce it. Theseus should make versions immutable by construction, with a new key per version.

### 5.3 Prior art: what each system covers (from the papers' own text)

| System | Determinism scope | Failures | Dynamic mixture | Checker |
|---|---|---|---|---|
| OPEN-1B [Doc] | Bitwise across hardware and topology (RepOps kernels §3.1; all-to-all plus an ascending-order local sum, App. A; Philox) | Stop and restart from historical checkpoints. Restarts were checked by comparing hashes of repeated steps (§3.4: 7 segments). | **No.** One global mix RNG uses fixed token-share weights (§2.3). | Yes. Per-step replay on one device, with collective auditors (§6). |
| Zephon [Doc] | Global batch sequence for a fixed semantic specification `Π = (I, P, N)` with a fixed lane count. The paper states that identical global batches do not imply bit-identical model states. | Checkpoint and resume. Flush sentinels every K chunks per lane (§7.3). | The WorkSource "can adjust weights in between chunks" (§4.4). Determinism is defined for a *fixed* Π. | No model-state checker. Batch SHA comparison. |
| Decoupled DiLoCo [Doc] | Bitwise replay *given* a recorded tape | Asynchronous quorum K; tape of participants and weights (§E.1) | Not covered | Replay mode (bitwise) |
| TorchFT [Code] | None by default | Live, per replica group; heal from peer | Not covered | No |
| EasyScale (cited in Zephon's related work) [Doc, secondhand] | Bitwise across GPU counts using logical workers and saved RNG and index state; assumes indexable data | - | - | - |

Not verified: ByteCheckpoint, Mixtera's internals (only the abstract-level claims: chunks of pointers following the current mixture; ADO dynamic mixing), and the FT-HSDP paper body beyond its abstract (98K-GPU stall reduced from 10 to 3 minutes). None of these gaps changes the recommendation. ByteCheckpoint is the most relevant one to read before Stage 4.

**The gap Theseus targets** [Inference]: the intersection of a live-failure runtime (TorchFT), a canonical data stream with logged feedback-driven policy changes (Zephon or OPEN-1B, plus a policy log), and an auditor that runs **over crash histories** (OPEN-1B, plus fault injection).

---

## 6. Experiments (all executed here; outputs are saved)

The environment: Python 3.12.3, numpy 1.26.4, 14 CPUs, ext4 on LVM. Each script runs with `python3 -I research/experiments/<name>.py`. E5 also takes a scratch-directory argument.

### E1: reduction order, divergence, write amplification (`e1_reduction_determinism.py`, output `e1_output.txt`)

**Setup.**

- There are L=16 logical gradient shards of 1M float32 elements each.
- The ring is emulated with the true reduce-scatter accumulation order per chunk.
- In canonical mode, each worker reduces its contiguous subtree, then the workers' results are combined by a binary tree.
- The training run is a 64-256-10 MLP with Adam, float32, 400 steps, with identical data and initialization in every run.

**Results.**

- H1 confirmed. A ring changed 62.3%, 68.7%, 70.8% and 61.6% of elements bitwise for W = 2, 4, 8 and 16, relative to W=1.
- H2 confirmed. Canonical mode changed 0% for every W.
- H3 confirmed. Ring W=4 against ring W=8 gave a relative L2 difference of 4.2e-9 at step 1, 1.9e-8 at step 10, 6.0e-8 at step 100, 5.6e-5 at step 200 and 5.8e-4 at step 400. The fraction of differing parameters went from 1.06% to 99.97%. Canonical W=4 and W=8 runs were bitwise identical at all 400 steps.
- H4 confirmed. The fraction of state elements changed per step had a minimum of 0.9999 and a mean of 1.0000.

**Limitations.**

- It is a small MLP. The growth rate is model-specific, but the direction (amplification) is the known chaotic behavior of SGD.
- Everything ran in a single process, so BLAS determinism across separate processes was not tested (V1).

### E3: commit protocol with exhaustive crash injection (`e3_commit_protocol.py`, output `e3_output.txt`)

**Setup.**

- D=1024 parameters, L=8 logical shards, K=4 optimizer shards, T=10 steps.
- The W schedule is 4→2→8→1.
- Data is mixed from 2 sources, using counter-based Philox for sample choice and for R_t (sample dropout).

**Results.**

- Golden run: 112 crash points, checker OK.
- Elastic run against a fixed W=1 run: final parameters bitwise equal.
- `theseus`: 112 of 112 crash points pass. The final state is bitwise equal to the golden run and the checker reports OK.
- `inplace`: 62 pass and 50 fail. All failures are crashes inside the shard-write window. The checker reports "step 0: logical shard 0 gradient differs from spec": it detects the mixed state when that state is next used.
- `no_fence` with a zombie message: the checker reports "step 6: logical shard 0 gradient differs from spec". The fault is localized to its data shard.
- `no_dedupe` with a duplicate: the checker reports "step 6: optimizer shard 0 differs from spec". All per-shard gradient hashes matched, which localizes the fault to aggregation, not data.
- Cost: 12,288 state bytes rewritten per step against a 431-byte manifest.

**Limitations.**

- This is a simulation. Messages are function calls, and the durable store is a dict with atomic put.
- Crashes are injected only at action granularity. Torn writes are not modelled; content hashes would catch them.
- The checker reuses `shard_grad`, `tree` and `adam_shard`. It is independent of *orchestration*, not of the *math*.

### E4: curriculum boundary (`e4_curriculum_boundary.py`, output `e4_output.txt`)

**Results.**

- H5 [Analytic, formula only]:
  - A mixed prefetch pipeline trains P × 1.05M tokens under the old policy after a decision.
  - A just-in-time plan trains (k−1) × 1.05M tokens, for *any* I/O prefetch depth. With k=1 that is zero.
- H6 [Tested]: one 1,048,576-token plan took 33.8 ms in pure Python and covered 702 documents.
- H7 [Tested]: recovering from (cursors, carry, policy log) gives bitwise-equal batch digests for a crash at every one of 12 steps. Histories with effective step 6 and effective step 7 first differ at step 6, so the boundary is exact.
- H8 [Tested]: best-fit packing without splitting wastes 0.337% when bins are flushed every step, 0.143% every 2 steps and 0.044% every 8 steps.

**Limitations.** Document lengths are synthetic lognormal values, capped at the sequence length. The test has no tokenizer cost and no model-in-the-loop selection.

### E5: durable commit cost (`e5_commit_cost.py`, output `e5_output.txt`)

- A 4 KiB manifest has a median cost of 2.03 ms (p90 2.63 ms).
- A 64 MiB shard has a median cost of 74.3 ms (p90 85.0 ms), about 903 MB/s.
- This was a local ext4 disk on LVM. These are microbenchmarks and are not production numbers.

---

## 7. Design trade-offs and alternatives

| Design | Correctness | Live elasticity | Cost | Verdict |
|---|---|---|---|---|
| **B0** Synchronous full checkpoint every N steps, restart on failure, in fresh directories | L0 holds if the data loader state is in the checkpoint. L2 holds only with canonical reduction. Loses up to N steps. | None (restart) | Snapshot bandwidth only. Simplest. | **The mandatory baseline.** Theseus must beat it on lost work or recovery time to justify itself. |
| **B1** TorchFT-style live fault tolerance (vote, then in-memory step, heal from peer) | No L0 (lossy data, participant-weighted AVG). No crash consistency of the job's state beyond peer copies. | Yes | Low | Baseline for availability |
| **B2** Theseus: manifest chain, canonical determinism, copy-on-write shards, periodic snapshot, heal or replay | L0, L1 and L2 (E3) | Yes, for any W dividing L | One more optimizer-shard version in memory until commit. Manifest commit ~2 ms per step. Replay ≤ N steps on recovery. | **Recommended** |
| **B3** Bitwise everything across heterogeneous hardware (OPEN-1B) | Strongest audit | Restart-based in their run | 5–12× kernel slowdown on GPU [Doc] | Out of scope. Adopt only its data-stream and reduction ideas. |

Curriculum alternatives:

| Design | Lag | Recovery state | When it loses |
|---|---|---|---|
| Mixed prefetch pipeline | P batches | Pipeline buffers, or flush sentinels (Zephon) | Always worse for lag |
| **Per-source queues plus just-in-time plan** | k−1 batches, with k=1 feasible (34 ms plan) | Cursors, a carry tuple and the policy log | When the policy-dependent stage is expensive: model-scored selection, heavy per-sample transforms after mixing |
| Speculative mixed prefetch with invalidation | ~0 when speculation is right | Buffers plus an invalidation log | Only if the above is shown too slow. **Do not build first.** |

Two fundamental limits:

- Elastic bitwise determinism *requires* fixed L and a fixed global batch. A float ring all-reduce cannot give it (F1). A fixed-point ring can, for 2× payload (E6, §13.3). A topology-invariant float reduction does not need more bandwidth [Analytic]. A reduce-scatter built from an all-to-all sends (W−1)/W × n per worker, the same as a ring reduce-scatter. It costs concurrent incast instead of W−1 sequential hops. OPEN-1B uses this pattern. [Doc, App. A]
- Recovery time trades against snapshot cost. Redo replay costs N × step time. A snapshot costs state size ÷ write bandwidth. Peer-held versions (TorchFT healing) avoid both for single-worker failures.

---

## 8. Failure modes (prioritized)

| # | Failure | Mechanism | Detection | Theseus mitigation | Residual risk |
|---|---|---|---|---|---|
| 1 | Crash during the sharded optimizer update | Some owners have written t+1, HEAD is still at t | Checker: grad or shard hash mismatch (E3 `inplace`) | Immutable versioned shard objects. HEAD CAS is the only commit point. | Memory for one extra optimizer-shard version (+3n/K floats per owner for Adam) |
| 2 | Coordinator crash between writing the manifest and the CAS | The manifest for t+1 exists but HEAD is at t | Recovery ignores manifests above HEAD | Re-execute step t. Its output is identical under L2, so this is idempotent. | Under L1 only, the re-executed manifest differs. Recovery must overwrite it, never "adopt" it. |
| 3 | A zombie worker from generation g−1 delivers late | The network delays the message across a recovery | Checker shows a data-shard gradient mismatch (E3 `no_fence`) | Every message carries (gen, step, l). The reducer rejects a mismatch. | A coordinator split-brain would produce two generations. That needs a lease or consensus (A4). |
| 4 | Duplicate message (retry) | At-least-once delivery | Checker shows a shard mismatch with matching gradient hashes (E3 `no_dedupe`) | Dedupe by logical shard id l | - |
| 5 | Worker count changes mid-run | Physical sharding changes | Checker plus bitwise comparison to the fixed-W run (E3) | Fixed L, contiguous assignment, canonical tree | W must divide L. A non-power-of-two W needs a different but still fixed tree. |
| 6 | Interrupted snapshot | Crash during a multi-file write | Manifest hash mismatch | New key per version. Commit = manifest written last, then fsync of file and directory, then rename (E5). | DCP-style in-place reuse breaks this (§5.2) |
| 7 | Curriculum change racing with recovery | The policy decision is in memory only | L0 check: the history's policy version does not match the plan | A policy change is itself a committed log entry with an `effective_step` ≥ (last planned step + 1) | Feedback loops: a policy computed from evaluations of S_t must also be logged, or computed deterministically from S_t. |
| 8 | Non-deterministic kernel (BLAS threads, a different binary) | Different reduction order inside GEMM | L2 check fails while L0 still passes | Pin threads (`OPENBLAS_NUM_THREADS=1`), pin `OPENBLAS_CORETYPE` and the numpy build, run a determinism self-test at startup | **Confirmed real (E7):** with OpenBLAS 0.3.29, threads=1 vs threads≥2 changed 7 of 8 GEMMs. Every thread count differed from every other. SSE-era vs AVX2 kernels changed 8 of 8. |
| 9 | Checker false confidence | The checker shares F with the runtime | A bug in F itself is not caught | Keep a second reference F (float64, or a naive loop) for an L1 check on sampled steps | Kernel correctness is out of scope. Say so in the claims. |
| 10 | A missing worker stalls a step | All L logical shards are required | Step timeout | Reassign the missing l to survivors in the new generation. Never re-weight. | Throughput dips during reassignment |

---

## 9. Recommended architecture (proposal)

### 9.1 Components and responsibilities

1. **Run spec** (immutable): seed, L, global batch size, model, optimizer hyperparameters, source manifests, initial policy.
2. **Planner** (pure function): `plan(t, policy_log, cursors, carry) -> (ids(B_t), cursors', carry')`. Concat-and-chunk by default. It runs k=1 step ahead.
3. **Coordinator**: owns the generation counter, HEAD and the manifest log. It assigns logical shards to workers and runs the commit.
4. **Worker**: computes gradients for its assigned logical shards. RNG is `Philox(seed, t, l, stream_id)`.
5. **Reducer**: all-to-all reduce-scatter with a fixed tree over l, plus fencing and dedupe. Every optimizer owner reduces its own slice.
6. **Optimizer shard owner**: copy-on-write Adam on its slice. It keeps version t until HEAD ≥ t+1. A peer replica holds a copy for healing.
7. **Snapshotter**: every N steps, writes all shard versions at step t to `snap/t/` and a snapshot manifest last.
8. **Checker** (separate process, separate code path for orchestration): reads manifests and snapshots and evaluates L0, L1 and L2 per step.

### 9.2 Manifest schema (v0)

```json
{ "step": 1235, "gen": 7, "prev_hash": "…",
  "plan": {"policy_version": 3, "cursors": [..], "carry": [src, doc, off]},
  "W": 4, "assignment": "contiguous",
  "grad_hash": {"0": "…", "…": "…"},
  "shards": [{"k": 0, "key": "shard/0/1235/g7", "hash": "…"}],
  "policy_log_tail": [{"version": 3, "effective_step": 1230, "weights": [..], "cause": "eval@1228"}] }
```

`prev_hash` chains the manifests, so a checker can detect a gap or a rewrite.

### 9.3 Invariants (the checker enforces all of them)

- I1 HEAD advances by exactly 1 per commit. `manifest[t+1].prev_hash = hash(manifest[t])`.
- I2 `ids(B_t) = plan(t, policy_log≤t, cursors_t, carry_t)`: L0.
- I3 `{l : contribution counted at t} = {0..L−1}`, each exactly once, all from generation `gen_t`.
- I4 `hash(shard_k^{t+1}) = hash(Adam_k(S_t, tree(grad_l)))`: L2 (or an ε bound for L1).
- I5 Every policy entry has `effective_step > ` the last step planned before the entry was committed.
- I6 The state visible after recovery equals `manifest[HEAD]` with matching hashes.

### 9.4 Explicitly excluded (and why)

- **Float ring all-reduce**: incompatible with elastic L2 (F1). Build either an all-to-all reduce-scatter with a canonical tree, or a ring over fixed-point int64 (E6). The fixed-point ring is the better learning project. It is order-free, works for any W, and is more accurate in E6. Its costs are 2× payload and a scalar max-allreduce.
- **Byte-level incremental checkpoints**: there is nothing to save with dense Adam (F3). Revisit only for sparse embeddings.
- **Tensor or pipeline parallelism**: does not affect the commit-protocol question. Flat 1-D ZeRO-1 sharding is enough.
- **Speculative data invalidation**: the just-in-time baseline (F5) makes it unnecessary until a measurement shows otherwise.
- **Consensus**: use a single coordinator with a durable log and a lease. State that this is a limit of the claims.

---

## 10. Validation and implementation roadmap (highest-risk first)

| Stage | Objective | Output | Acceptance criteria | Risk reduced |
|---|---|---|---|---|
| V1 (week 1) | Cross-process CPU determinism | **Partly done (E7).** OpenBLAS differs across thread counts and kernel families. It is stable at a fixed (threads, coretype) on one CPU. | Remaining: the same (threads=1, coretype) on two *different* physical CPUs. Also measure the slowdown of threads=1. | Item 8. Everything L2 depends on it. |
| S1 | Spec and checker first | `spec.F`, the manifest schema, a checker for I1–I6 | Reproduces E3's verdicts on recorded histories | Locks the contract before any runtime code |
| S2 | Single-host, multi-process runtime | TCP messages, fencing, dedupe, canonical reduce-scatter, copy-on-write Adam | E3's crash matrix passes with real `kill -9` at each action. Elastic W is bitwise equal to W=1. | Simulation-to-real gap |
| S3 | Planner and curricula | Per-source queues, just-in-time plan, policy log, eval-triggered policy changes | Exact boundary recorded. Recovery is bitwise equal. Lag = k−1 steps, measured. | R6 |
| S4 | Durability tiers | Peer-held versions, snapshot every N, replay-on-recovery | Crash of the whole job → recover to HEAD bitwise. Measure recovery time against N. | R5, cost curve |
| S5 | Baselines and cost study | B0, B1 (re-implemented, TorchFT-like) and B2 on the same model | Report: commit overhead as % of step time, recovery time, memory overhead, lag tokens, lost work per failure | The research contribution |
| S6 (optional, ₹5k–20k) | GPU or multi-machine | L0 + L1 claims on GPU, NCCL, real network | Same checker passes at L0/L1 | External validity |

Launch requirements for the research claim: V1 and S1–S5. S6 is an enhancement.

Decisions that are expensive to reverse, and must be fixed before S2:

- the fixed L and global batch contract;
- the manifest schema;
- RNG keying by (seed, t, l, stream).

Decisions that stay flexible: transport, snapshot cadence, packing algorithm.

---

## 11. Evidence and references

- TorchFT source, commit `85fbd2f` (2026-12-22): `torchft/optim.py:53-56`, `torchft/manager.py:432-520, 965-1064`, `src/manager.rs:451-510, 531-667`, `torchft/data.py` (docstring of `DistributedSampler`). https://github.com/pytorch/torchft
- PyTorch DCP: `torch/distributed/checkpoint/filesystem.py:765-801`, `main`, fetched 2026-12-24. https://github.com/pytorch/pytorch/blob/main/torch/distributed/checkpoint/filesystem.py
- OPEN-1B: A Fully Auditable Training Run, arXiv:2609.17380v1. Used: abstract, §2.3 (topologically invariant stream, fixed mix RNG), §3.1 (RepOps, Philox), §3.4 (7 segments, hash-validated restarts), the runtime-overhead section and App. B (overheads). https://arxiv.org/abs/2609.17380
- Zephon, arXiv:2610.03087v1. Used: §4.4 (WorkSource, "adjust weights in between chunks"), the elastic-determinism definition (fixed Π = (I, P, N); identical batches do not imply bit-identical states), §7.3 (flush sentinels), related work (EasyScale, Tenplex). https://arxiv.org/abs/2610.03087
- PyTorch blog on Zephon in TorchTitan: https://pytorch.org/blog/bringing-elastically-deterministic-data-loading-to-torchtitan-with-zephon/
- Decoupled DiLoCo, arXiv:2604.21428. Used: §E.1 (event tapes, bitwise replay bypassing the dynamic quorum). https://arxiv.org/abs/2604.21428
- FT-HSDP, arXiv:2602.00277 (abstract only): https://arxiv.org/abs/2602.00277
- Mixtera, arXiv:2502.19790 (abstract only): https://arxiv.org/abs/2502.19790
- NVIDIA Megatron Core bitwise-deterministic pretraining (search summary only, not read in full): https://developer.nvidia.com/blog/scale-bitwise-deterministic-pretraining-with-nvidia-megatron-core/
- MosaicML Streaming elastic determinism (search summary only): https://streaming.docs.mosaicml.com/en/latest/distributed_training/elastic_determinism.html
- Experiments: `research/experiments/e1_*.py`, `e3_*.py`, `e4_*.py`, `e5_*.py`, each with a `*_output.txt`.

What I did not verify:

- ByteCheckpoint;
- the bodies of the FT-HSDP and Mixtera papers;
- the claim in the brief about OpenAI's Training Runtime job posting;
- GPU behavior of anything.

---

## 12. Research verdict

- **What we must understand.** A training step is a distributed transaction. Its inputs must be pinned by pure functions or by log entries. Numerical "closeness" does not compose over time, so verification must happen per step.
- **Recommended approach.** A manifest-chain commit with HEAD CAS, immutable optimizer-shard versions, generation fencing, dedupe by logical shard, a canonical reduce-scatter over a fixed L, counter-based RNG, a just-in-time curriculum plan with a logged policy, periodic snapshots, and a per-step checker that is independent of orchestration.
- **Why.** E3 shows that this design survives every injected crash point and fault, and that the checker localizes the bugs that matter. E1 shows that the alternatives (ring reduction, end-to-end tolerance bounds, incremental byte checkpoints) fail for structural reasons.
- **Biggest trade-offs.**
  - One extra optimizer version in memory, against atomicity.
  - Fixed L and a fixed global batch, against elastic freedom.
  - Plan-ahead depth k, against curriculum lag.
  - Snapshot interval N, against recovery replay time.
- **Biggest risks.**
  - The checker shares F, so it does not check kernel correctness.
  - CPU determinism across processes is unverified (V1).
  - OPEN-1B, Zephon and TorchFT may converge on this space within months.
  - Scope creep from the original from-scratch list.
- **What to avoid.**
  - Building a *float* ring all-reduce, byte-level incremental checkpoints or speculative data invalidation first.
  - Claiming "bounded numerical difference" end to end.
  - Claiming novelty for determinism or checking in isolation.
- **Next steps.** V1 first, then S1: write the spec and the checker before any runtime code.

---

## 13. Round 2 (2026-12-25): root concepts, rivals, new experiments

Round 2 read 13 more primary papers in full text, obtained with `pdftotext`. It also ran three new experiments (E6–E8). It corrects two round-1 claims (F1, F2) and sharpens the thesis.

### 13.1 The root: Theseus is "a deterministic database for training"

Every hard part of the brief maps onto a solved problem in databases or distributed systems. The mapping also says which machinery to keep and which to drop.

| Root concept | What it says | Mapping to training | Consequence for Theseus |
|---|---|---|---|
| **Deterministic databases (Calvin, SIGMOD'12)** [Doc] | The system logs the *input* order before execution. Execution is deterministic, so transactions "can still be committed" through nondeterministic node failures. That "eliminates the primary justification" for 2PC. Checkpointing plus determinism "completely removes the need for physical REDO logging". | A step's input is (S_t, plan_t, rng keys). Under L2 the step function F is deterministic. | **Under L2, the commit is just an append of plan_t to a replicated log ("input commit").** State hashes become *checks*, not the commit. Under L1, F is not deterministic, so Theseus must commit *outputs* (state hashes plus an atomic swap): that is E3's protocol. *The commit-protocol cost is the price of nondeterminism.* This is the central, measurable thesis. |
| Calvin's "dependent transactions" (read and write sets unknown until reads execute) [Doc] | They are not natively supported. They need a reconnaissance pass. | Feedback curricula (ODM updates the mixture *every iteration* from training loss [Doc, ODM Fig. 2]) make plan_{t+1} depend on S_t. | Plan-ahead k ≥ 1 is forced. plan_{t+1} can be fixed only after loss_t exists. It can run during backward(t), and the 34 ms plan cost (E4) fits there. |
| **ARIES / WAL** [Analytic] | Log before data. Redo and undo. Physiological logging. | The manifest is the log. "Redo" is recomputation. | No undo is needed with copy-on-write. The WAL rule becomes "manifest durable before HEAD moves". |
| **Shadow paging (System R)** [Analytic] | Rejected for databases: it copies unchanged pages and destroys locality. | Dense Adam dirties **100%** of the state every step (F3). | The classic objection disappears. Shadow paging (copy-on-write versions) costs no extra writes in training. It costs one extra version of *memory*. This explains *why* E3's design is cheap here when it is not in a DBMS. |
| **Chandy–Lamport snapshots** [Analytic] | A consistent cut needs the process states plus the in-flight channel state, recorded with markers. | Synchronous SGD's step barrier is a consistent cut for free. The real channel state is in-flight *data*: prefetched chunks and partially packed bins. | Zephon's flush sentinels [Doc, §7.3] are, in effect, C-L markers through the pipeline DAG. A just-in-time plan removes the policy-dependent channel state entirely (E4). C-L proper is needed only for asynchronous designs (DiLoCo, parameter servers). |
| **State machine replication (Schneider)** [Analytic] | Deterministic replicas given the same input stay identical. Recovery works by state transfer. | Pure data-parallel replicas *are* state machine replicas. TorchFT healing and JIT checkpointing (EuroSys'24: "a single minibatch iteration of work replayed" [Doc, abstract]) exploit this redundancy. | ZeRO sharding *removes* the redundancy, so replication must be added back explicitly (Gemini: in-memory peer checkpoints "every iteration" [Doc, abstract]). The trade-off: optimizer memory against recovery source. |
| **2PC** [Code, Analytic] | Prepare, then commit. Blocking if the coordinator fails. | TorchFT `should_commit` is a *prepare vote* (`manager.py:965`). The mutation then happens in memory. | Under L2 (Calvin argument) a coordinator crash is fixed by re-execution, so 2PC is not needed. Under L1 the HEAD swap is the commit record, and a coordinator lease or consensus is needed. |
| **Elle (VLDB'20)** [Doc] | Checker power depends on *recoverability and traceability*: every observed version maps to a unique writer. Its checks run in linear time and give local counterexamples. | Manifest chain with `prev_hash`, unique shard-version keys, per-logical-shard gradient hashes. | Design the history for the checker. E3's localizations ("step 6, logical shard 0") are Elle-style local counterexamples. |
| **Verde (Gensyn'25)** [Doc] | A referee bisects over checkpoint hashes to "the first training step and operator" of disagreement. It assumes bitwise reproducibility. RepOps costs ~60% on Llama-3.1-1B (A100). | Localizing divergence. | Use hierarchical hash commitments (step → shard → logical shard → operator). Bisection then replaces a linear replay. |
| **ReproBLAS (Demmel–Nguyen)** [Doc] | Summation by pre-rounding is independent of order, at roughly 7n flops. MPI reduction operators are available. | Gradient all-reduce. | E6: a fixed-point ring is bitwise invariant. It is *known* HPC technique. It is new only in this setting, so do not claim it as novel. |

### 13.2 Rival matrix (round 2 additions)

| System | What it guarantees | Restart or live | Data and curriculum | What it does not do (vs Theseus) |
|---|---|---|---|---|
| **EasyScale** (SC'23) [Doc §3.3] | D0 static, D1 elastic, D2 heterogeneous determinism. Uses virtual communication ranks, records the gradient-bucket mapping, saves RNG state, fixes cuBLAS/cuDNN `algo_id`. D0/D1 overhead "negligible". It names hidden state such as BatchNorm running stats and the DDP bucket rebuild. | Restart from on-demand checkpoint | Indexable data only (per Zephon) | No live failure handling, no crash-consistency spec, no curriculum, no checker |
| **OPEN-1B** (2026) | Bitwise across hardware | Restart (7 segments) | Fixed mixture | No live faults, no dynamic mixture |
| **TorchFT** | Availability | Live | Lossy | No logical history (§5.1) |
| **Gemini** (SOSP'23) | Recovery >13× faster. In-memory checkpoint every iteration in peer CPU memory, with placement and traffic scheduling. | Restart from memory | - | Consistency of data and RNG not covered (per ByteCheckpoint's related work: Check-N-Run and Gemini assume "consistent parallelism") |
| **JIT checkpointing** (EuroSys'24) | Checkpoints at failure time from data-parallel replicas; replays ≤1 minibatch | Restart | - | Abstract only; not read in full |
| **CheckFreq** (FAST'21) | Snapshot/persist split, overhead ≤3.5%, resumable iterator (exactly once per epoch) | Restart | Fixed | - |
| **Check-N-Run** (NSDI'22) | Incremental checkpoints, 6–17× less write bandwidth, because recsys updates only part of its state | - | - | Confirms F3's boundary: incremental helps only with *sparse* updates |
| **ByteCheckpoint** (NSDI'25) [Doc, "Dataloader and extra states"] | Load-time resharding. Dataloader state = per-worker token buffers plus per-source offsets plus sampling ratios, "merged and redistributed" on parallelism change | Restart | Physical resharding of loader state | [Inference] Logical sample order across a resharding is not claimed. Zephon's critique of 1-to-1 loaders applies. |
| **Tenplex** (SOSP'24) | Parallelizable tensor collections that repartition model *and dataset* state on a GPU change | Restart | Repartitioned | Not read in depth |
| **Grain** (Google) [Doc, docs] | Deterministic resume from a small JSON of processed indices; host expansion factor | Restart | Fixed | - |
| **TrainCheck** (OSDI'25) [Doc] | *Inferred* invariants (Consistent, EventContain, APISequence…) mined from healthy traces. Detected 18 of 20 real silent bugs within one iteration. | Online | - | Statistical and inferred. It complements Theseus: it can catch bugs *inside F*, which a refinement checker that shares F misses (§8 item 9). |
| **AEGIS** (OSDI'26) [Doc] | Online SDC detection: a cheap sensor, then a verifier that "lazily replays" and compares bitwise. 18 SDCs and 13 faulty GPUs in 35M GPU-hours, 0.86% overhead. *SDCs reproduce non-deterministically.* | Online | - | Replays single computations, not a history spec |
| **ByteRobust** (SOSP'25) | 97% effective training time (ETTR) on 9,600 GPUs; prefers isolating faulty machines over finding root cause | Live ops | - | Infrastructure layer; dual-phase replay not verified |

### 13.3 New experiments

**E6: order-independent fixed-point all-reduce** (`e6_reproducible_sum.py`, output `e6_output.txt`).

- One scalar max-allreduce sets a global grid. Values are rounded to int64 and summed exactly with a ring.
- **H9 confirmed.** 16 of 16 (W, ring start, shard permutation) variants were bitwise equal to W=1.
- **H10 confirmed.** Maximum relative error was 5.95e-8, and 100% of elements equalled the correctly rounded exact sum. A float32 fixed tree had a maximum relative error of 9.38e-4 and only 48% of elements correctly rounded.
- Cost: 2× payload plus one scalar reduction per tensor.
- Caveat: a single per-tensor grid loses elements smaller than about 2^-57 × max. Use per-block grids for high dynamic range.
- Design consequence: order-freedom allows any W (including non-powers of two) and summing in arrival order (helps with stragglers). This **corrects round-1 F1**.

**E7: BLAS determinism (V1)** (`e7_blas_determinism.py`; outputs `e7_output.txt` for system numpy, `e7_output_openblas.txt` for the PyPI wheel).

- The system numpy links netlib reference BLAS. That is deterministic, but slow: 3.4 s against 0.71 s for a 1500³ float32 GEMM with single-threaded OpenBLAS.
- With numpy 2.2.6 and scipy-openblas 0.3.29:
  - **H11 confirmed.** threads=1 against threads≥2 matched only 1 of 8 products. threads 3, 4, 8 and 14 each matched only 2 of 8 against threads=2.
  - **H13 confirmed.** Forcing SSE-era kernels (Prescott, Nehalem, Sandybridge) matched 0 of 8 against AVX2. Haswell and Zen kernels matched 8 of 8 against the default.
- **H12 confirmed.** Splitting a 32-row shard into 2×16 microbatches changed 68% of gradient elements. The logical shard must be the atomic unit of compute and accumulation.
- Limitation: everything ran on one CPU (Intel Core Ultra 7 255U). The same coretype on different physical CPUs is untested.

**E8: feedback curricula turn numeric noise into data divergence** (`e8_feedback_curriculum.py [hidden]`, output `e8_output.txt`).

- The policy is an ODM-style Exp3 mixture updated every step from per-source training loss.
- Convex softmax regression: the policy difference max|Δπ| stayed around 1e-8 and parameter difference around 2e-7. The expected number of flipped sample sources was 0.003, and 0 were observed. **H14 rejected for convex models.**
- MLP with a 128-wide hidden layer and a float ring, W=4 against W=8:
  - The first sample drawn from a *different source* came at step 340.
  - 354 of the following 1,160 steps had different batches.
  - Relative parameter difference reached **0.24 by step 1000 and 0.34 by step 1500**.
  - With the canonical tree: identical at all 1,500 steps.
- **H14 confirmed for non-convex models.** Numeric noise leads to data divergence, which compounds into model divergence. The positive feedback is far stronger than E1's 5.8e-4 without a curriculum; the models differ, so the comparison is indicative only.
- Consequence: **under L1 the policy vector π_t must be logged every step, or L0 breaks.** Under L2 it can be recomputed. I did not find this interaction described in any source I read (Zephon, OPEN-1B, ODM, Aioli). That absence is not proof of novelty.

### 13.4 Threat model (made explicit)

- **In scope:**
  - crash-stop failures;
  - omission and delay (zombie workers);
  - duplicate delivery;
  - membership change;
  - runtime and orchestration bugs;
  - silent data corruption, as a *detected* mismatch.
- **Out of scope:**
  - malicious trainers (Verde and OPEN-1B cover these);
  - Byzantine coordinators;
  - bugs inside F itself, unless a TrainCheck-style or float64-reference second check is added.
- **SDC rate:** Llama 3 405B pre-training had 419 unexpected interruptions in 54 days, about one every 3.1 hours [Analytic from Doc, Table 5]. 6 of them (1.4%) were attributed to SDC. AEGIS shows that SDCs reproduce non-deterministically. A per-step L2 checker on *other hardware* therefore flags SDC with no false positives from numerical noise. A mismatch means either SDC or a bug. Re-running on a third machine tells the two apart. This is the strongest practical value proposition found so far for the checker.

### 13.5 Sharpened research question and novelty audit

**Question.** What does each guarantee level (L0, L1, L2) cost in a live, elastic, fault-tolerant runtime with feedback curricula? Under L2, does an *input-commit* (Calvin-style) protocol remove the need for an output commit across shards, and at what kernel-determinism cost?

| Claim | Status after round 2 |
|---|---|
| Bitwise elastic determinism | Prior art (EasyScale D1, OPEN-1B). **Not novel.** |
| Independent per-step checker | Prior art (OPEN-1B auditors, Verde bisection, AEGIS replay). **Not novel alone.** |
| Live fault tolerance | Prior art (TorchFT, FT-HSDP). **Not novel.** |
| Order-independent all-reduce | HPC prior art (ReproBLAS). Not novel. Its use in training rivals was not seen. |
| A checker over *crash histories* with exhaustive fault injection and a formal L0/L1/L2 spec | Not found in sources read. **Candidate contribution.** |
| Input-commit vs output-commit cost study for training (Calvin applied to SGD) | Not found in sources read. **Candidate contribution.** |
| Feedback curricula turn L1 noise into L0 violations, and the policy-logging rule (E8) | Not found in sources read. **Candidate contribution.** |
| Curriculum effective-boundary semantics with a just-in-time plan | Zephon allows weight changes "in between chunks". The boundary or lag semantics were not found. **Candidate, minor.** |

### 13.6 Roadmap changes

- **V1 is now mostly answered.** Pin `OPENBLAS_NUM_THREADS=1` and `OPENBLAS_CORETYPE`, or use netlib or your own kernels for L2. Add a startup self-test that hashes a fixed GEMM.
- **New S2b:** fixed-point ring all-reduce over TCP. This keeps "ring all-reduce" in the from-scratch learning list, now compatible with L2.
- **New S5 axis:** input-commit (L2) against output-commit (L1) on the same workload. Measure commit latency, coordinator-failure recovery, and memory.
- **New S3 test:** an ODM-style feedback policy under L1 with and without π-logging. The checker must flag the run without logging (reproduce E8 in the runtime).
- **S6 option:** a cheap SDC-injection study. Flip one bit in a GEMM output on one worker and measure detection by the sampled-step checker against an AEGIS-like sensor.

### 13.7 Round 2 references (full text read unless marked)

- EasyScale, arXiv:2208.14228 (§3.3 "Eliminating Non-determinism", D0/D1/D2). https://arxiv.org/abs/2208.14228
- TrainCheck, OSDI'25, arXiv:2506.14813 (relations, inference). https://arxiv.org/abs/2506.14813
- Verde, arXiv:2502.19405 (bisection, RepOps overhead). https://arxiv.org/abs/2502.19405
- Gemini, SOSP'23 (abstract, §3 placement). https://cdn.amazon.science/29/31/6523473f48e4af52252bac56ef51/gemini-fast-failure-recovery-in-distributed-training-with-in-memory-checkpoints.pdf
- ByteCheckpoint, NSDI'25, arXiv:2407.20143 (dataloader state, metadata). https://arxiv.org/abs/2407.20143
- ODM, arXiv:2312.02406 (per-iteration Exp3 mixture). https://arxiv.org/abs/2312.02406
- Aioli, arXiv:2411.05735 (rounds, LearnParams). https://arxiv.org/abs/2411.05735
- Llama 3, arXiv:2407.21783 (Table 5 and surrounding text). https://arxiv.org/abs/2407.21783
- AEGIS, OSDI'26 (two-stage sensor and verifier, Observation 1). https://www.usenix.org/conference/osdi26/presentation/lei
- SDC in LLM pretraining, arXiv:2604.00726 (recompute-last-step mitigation; skimmed). https://arxiv.org/abs/2604.00726
- Calvin, SIGMOD'12 (§1–§5, determinism, dependent transactions, checkpointing). https://www.cs.princeton.edu/courses/archive/fall19/cos418/papers/calvin.pdf
- Elle, arXiv:2003.10554 (recoverability, traceability). https://arxiv.org/abs/2003.10554
- Tenplex, SOSP'24, arXiv:2312.05181 (abstract only). https://arxiv.org/abs/2312.05181
- Abstract or search summary only: JIT checkpointing (EuroSys'24, https://tanmaey.github.io/publications/JIT-checkpointing), CheckFreq (https://www.usenix.org/conference/fast21/presentation/mohan), Check-N-Run (https://www.usenix.org/conference/nsdi22/presentation/eisenman), ByteRobust (https://arxiv.org/abs/2509.16293), Grain (https://google-grain.readthedocs.io), ReproBLAS (https://bebop.cs.berkeley.edu/reproblas).

---

## 14. Round 3 (2026-12-25): is the problem real, can the whole thing be built better, is it worth it?

Prior art is not the question here. The question is whether the problem exists in the field and whether building the whole system is justified.

### 14.1 Split the problem: "transactional training" is five problems with different reality

| Sub-problem | Who has it | Evidence | Verdict |
|---|---|---|---|
| **P1 Goodput under failures** (time lost to crashes and restarts) | Only large jobs | Llama 3: 419 unexpected interruptions in 54 days on 16,384 GPUs, so about 1 per 50,700 GPU-hours [Analytic from Doc, Table 5]. Job MTBF ≈ 50,700/N hours: **N=8 → ~264 days, N=1,024 → ~2 days, N=16k → ~3 h, N=100k → ~30 min** (assumes Llama-like hardware and linear scaling). FT-HSDP: effective training time 44% → 80% at about 100k GPUs [Doc]. ByteRobust: 97% [Doc]. | **Real, but only at ≥ ~1k GPUs.** It is owned by frontier-lab infrastructure teams. You cannot measure it at ₹0. |
| **P2 Resume and elastic correctness** (data position, RNG, optimizer and scheduler state, torn or mixed checkpoints, group state) | **Every** job that checkpoints: SLURM time limits, preemption, spot instances, rollbacks after loss spikes, config changes | 16 issues filed in 2026 in 7 stacks, by 13 distinct reporters (§14.2). Several were fixed by maintainers, so they are accepted as real. E10 reproduced two classes in HF Trainer on CPU. | **Real and universal, but silent.** Every issue had 0 reactions, so the pain is *latent*. Users rarely detect it, so they rarely complain. |
| **P3 Reproducibility confound in research ablations** | Model-development teams running ablations | Zephon Fig. 8: changing only the GPU count spread 1B-model eval scores by **0.922 pp** (DCLM Core) and 0.555 pp (FineWeb). The "meaningful difference" thresholds are ~0.2 pp and ~0.15 pp, so the spread is about 4× the threshold. With elastic determinism the spread was 0.061 pp and 0.007 pp [Doc]. | **Real and quantified.** Nondeterminism can reverse ablation conclusions. |
| **P4 Verifiability, audit, SDC detection** | Large-scale trainers (SDC); open-model publishers and regulators (audit) | SDC: 6 of 419 Llama 3 interruptions; AEGIS found 18 SDCs in 35M GPU-hours. Audit: OPEN-1B exists because the demand exists. | Real for SDC at scale. Audit demand is emerging and speculative. |
| **P5 Dynamic curricula plus determinism** | Teams using online mixing (ODM, Aioli, ADO) | E8 shows the failure mechanism. I found no field reports or adoption data for online mixing in production. | **Weakest evidence.** The mechanism is real; demand is unproven. |

### 14.2 Field evidence for P2 (GitHub issues, searched 2026-12-25)

Every issue below is mapped to a root cause.

| Issue | What breaks | Silent? | Root-cause class |
|---|---|---|---|
| deepspeedai/DeepSpeed#9066, huggingface/transformers#50677, pytorch/torchtitan#6064, allenai/OLMo-core#966 | After a rollback, a crash during a save leaves a checkpoint that mixes two runs (or blocks every restart). The first three load without error. | **Yes** | **C1: in-place overwrite of a committed version** |
| pytorch/torchtitan#6093 | Compiled-kernel choice depends on process history, so a resumed run is not bitwise identical | Yes | **C2: state not captured** (hidden state) |
| huggingface/accelerate#4653 | After `load_state` the global RNG is one draw ahead | Yes | C2 |
| huggingface/accelerate#4330, #4480 | Shuffle order not restored; resume at an epoch boundary replays the whole epoch | Yes | C2 |
| allenai/OLMo-core#929 | Resume after a batch-size increase silently replays data | Yes | **C3: cursor in physical units (batches), not logical units (samples)** |
| **E10 (this work), HF Trainer 5.27.1** | Resume at a different batch size silently skips 80 of 80 samples (one warning only) | Yes | C3 |
| meta-pytorch/torchft#415 | A failed heal on one worker leaves its replica group at two steps. One worker trains on old weights. | **Yes** | **C4: non-atomic group transition** (no generation fence) |
| meta-pytorch/torchft#421 | `init_sync` at step 0 loads ranks from different replica groups | Yes | C4 |
| pytorch/torchtitan#6317 | Local SGD finishing with fewer replicas reaches the same step count with less data coverage | Yes | **C5: no logical history** (step count stands in for data) |
| NVIDIA/Megatron-LM#5281 | A replica-retrieved local checkpoint is corrupt, giving NaN 3 iterations after load and an infinite restart loop (44 cycles observed) | No (loud) | **C6: no integrity validation and no fallback** |
| **E10 (this work), HF Trainer 5.27.1** | A crash mid-save leaves `checkpoint-20` without `trainer_state.json`. `resume_from_checkpoint=True` selects it and fails with `FileNotFoundError` on every restart. | No (loud) | C1 + C6 |
| NVIDIA/Megatron-LM#8632, pytorch/torchtitan#6653 | Resharding resets the AdamW step; resuming with a changed optimizer config keeps the old hyperparameters | Partly | C2 |
| E9 (this work) | **The happy path works.** HF Trainer resume right after a complete save is bitwise exact (data, loss, params), with and without gradient accumulation. | - | - |

**The key result: six root causes, three design rules.**

1. Immutable versions plus a single commit point plus hash validation remove C1 and C6. E3 tested this: 112 of 112 crash points passed.
2. All state is a pure function of logical coordinates (seed, step, logical sample id), and cursors are kept in logical units. This removes C2, C3 and C5 (E3, E4).
3. Generation-fenced, all-or-nothing group transitions remove C4 (E3 `no_fence`).

The bugs are not random. They are what happens when state is spread across many owners (model, optimizer, loader, RNG, scheduler, compile cache, fault-tolerance manager) with no transaction boundary and no history specification. Every framework patches these one at a time (several issues are fixed), and new ones keep appearing because the structure is unchanged.

### 14.3 Can the *whole thing* be built better?

The answer depends on what "better" means.

- **As a production GPU training runtime that beats torchtitan + TorchFT + DCP: no.** Its value lies in scale behavior (P1 shows up only at ≥ ~1k GPUs), in GPU kernels (bitwise GPU kernels cost 1.6–12× [Doc: Verde, OPEN-1B]), in NCCL-level collectives, and in ecosystem integration. A ₹0 CPU project cannot build or *validate* any of these. Rewriting the frameworks also does not remove C1–C6. It only removes them if the rewrite is correct by construction.
- **As whole-system semantics: yes.** Better here means correct by construction: one transaction boundary, logical coordinates and a checkable history. E3 shows this design removes all six root causes, at the cost of a ~431 B manifest per step and one extra optimizer-shard version in memory. That is *better* in a way the existing stacks structurally are not. They bolt each mechanism on separately (loader state, DCP, TorchFT, RNG), so their failures are interactions between pieces. E8 (curriculum × reduction order) and torchft#415 (heal × group) are examples.
- **But better semantics inside a toy runtime helps no user.** Nobody will train on a CPU numpy runtime. The value has to reach the real stacks.

### 14.4 Is it worth the hassle? A decision by goal

| Your goal | Original plan (build everything from scratch, 4–8 months) | Reframed plan (below) |
|---|---|---|
| Learn distributed systems deeply | **Worth it.** Very high learning value. | Also high |
| Strong signal for a training-runtime role | Medium. A CPU toy is easy to dismiss. | **High.** Real bugs found in torchtitan, Megatron, HF and TorchFT by a principled checker, with a spec, are hard to dismiss. |
| Research paper | Medium. A cost study only. | **High.** It follows the crash-consistency-study genre: Pillai et al., "All File Systems Are Not Created Equal", OSDI'14 (known reference, not re-read here), and Jepsen/Elle. |
| Product or startup | **No.** Few buyers, labs build in-house, pain is silent (0 reactions). | Still weak as a product |
| Replace TorchFT in production | No | No |

### 14.5 Recommended reframe: Theseus = spec + reference runtime + "Jepsen for training"

1. **Spec** (L0/L1/L2 and invariants I1–I6, §9.3). This is the definition of "correct" that every framework lacks.
2. **Small reference runtime** (E3 grown to multi-process TCP). Its job is to prove the spec is achievable and to measure its cost: input-commit against output-commit. This keeps the from-scratch learning, but only the parts that answer a question.
3. **Fault-injection harness and checker against real stacks** (E9/E10 grown up):
   - crash at every save and step point;
   - rollback scenarios;
   - config changes on resume (batch size, world size);
   - elastic membership changes (TorchFT on CPU with Gloo);
   - resume-equivalence at L0, and at L2 on CPU.

   It costs ₹0: E9 and E10 ran on CPU, and so did several upstream repros (transformers#50677, accelerate#4653, torchft#415). The deliverable is bug reports plus a reusable CI test suite that frameworks can adopt.

**Go/no-go gate (3 weeks, ₹0).** Build the harness MVP against HF Trainer, torchtitan (CPU/Gloo), OLMo-core and TorchFT.
- **Go:** it finds ≥ 3 *new* (not already filed) correctness bugs, at least one of them silent.
- **No-go:** it finds none. The frameworks have converged, so narrow the project to the reference runtime and cost study, or stop.

**Risk.** Systematic auditors are already sweeping these classes. One reporter filed the same torn-checkpoint class against 4 frameworks on 2026-11-12. Individual bug finds will thin out over time. The durable value is the spec plus the reusable harness, not the bug count.

### 14.6 New experiments

- **E9** (`e9_hf_resume_probe.py`, output `e9_output.txt`): HF Trainer (transformers 5.27.1, torch 2.16.0 CPU). A hard crash right after a complete save, resumed in a new process, is **bitwise identical** to the uninterrupted run: sample ids, per-micro-batch loss and final parameters, at grad_accum 1 and 2.
- **E10** (`e10_hf_edge_probe.py`, output `e10_output.txt`): both bugs were predicted from source (`trainer.py:3411-3465`, `trainer_utils.py:270`, `trainer.py:1709-1724`) and reproduced:
  - A torn save makes `resume_from_checkpoint=True` fail with `FileNotFoundError ... checkpoint-20/trainer_state.json` on every restart. It never falls back to checkpoint-10.
  - A batch-size change on resume skips 80 samples silently (logical position 160 instead of 80). The only signal is a warning.
- **Not yet checked:** whether maintainers consider E10-B a bug or accepted semantics. It is not filed upstream.
