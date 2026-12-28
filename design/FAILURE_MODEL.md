# Theseus failure model v1 (proposed)

Date: 2026-12-25. Defines which faults Theseus tolerates, which it only detects, and which it ignores. For each consequential failure it records exactly how the system returns to a valid state. Contract: `SPEC.md`. Design: `ARCHITECTURE.md`.

## 1. Fault classes

| Class | Definition | Tolerated (safety kept) | Notes |
|---|---|---|---|
| **F-crash** | Any process (coordinator, worker, init, harness) stops at any instruction. The kernel then closes its fds, releases its flock and keeps the page cache | Yes | The primary class. Tested with enumerated failpoints and random SIGKILL |
| **F-pause** | A process stops for any duration and then continues: SIGSTOP/SIGCONT, swap, scheduling. It may act on stale beliefs after resuming | Yes | Zombie workers; a paused coordinator keeps its lock, which costs liveness only |
| **F-msg** | Pipe messages are lost (the process died), delayed, duplicated (by retry) or reordered. A pipe cannot corrupt bytes in transit, but fuzz tests corrupt them anyway | Yes | Messages are hints; the store is the truth |
| **F-io** | ENOSPC, EIO, EDQUOT, a short write, or a failed fsync | Yes. The operation fails and no commit happens. A failed fsync is treated as fatal for that attempt: the coordinator exits 1 and recovery restarts from disk | fsync errors are not retried in place, because after a failed fsync the page state is unknown |
| **F-power** | A power cut. Unfsynced data and metadata may be lost or torn. Fsynced data survives on honest local disks | **Assumed** (A-FS1). Protocol checked against a POSIX model in `PLAN.md` M4 | `tools/power.py` (crash-state enumerator) |
| **F-value** | A process produces wrong bytes while following the protocol: a bug, an SDC, or a malicious actor | **Detected, not contained** (SPEC N8) | The online publish byte-compare catches it only when the work was duplicated |
| **F-config** | An operator resumes with a different config, binary or dataset | Rejected (G9) | - |
| **Out of scope** | Byzantine coordinator; NFS or FUSE filesystems; disks that ignore flush; kernel bugs; tampering by another user; multi-host partitions | - | SPEC N8, N9 |

## 2. Crash points (failpoint catalogue)

Every action boundary listed here is a named failpoint `fp!("…")`. Setting `THESEUS_FP=<role>:<n>` makes the process SIGKILL itself at the n-th failpoint hit; count mode lists the hits. Data writes are chunked at 64 KiB, and every `write(2)` is a failpoint, as in F3.

| Role | Failpoints, in order |
|---|---|
| init | `init.s0_written*` · `init.s0_fsync` · `init.s0_link` · `init.objects_fsync` · `init.genesis_written` · `init.genesis_fsync` · `init.genesis_link` · `init.c0_written` · `init.c0_fsync` · `init.c0_link` · `init.commits_fsync` |
| coordinator: recovery | `rec.locked` · `rec.commits_fsynced` · `rec.validated` · `rec.tmp_cleaned` · `rec.scratch_gc*` · `rec.objects_gc*` · `rec.side_effects` |
| coordinator: step | `step.dispatched` · `step.grads_read` · `step.reduced` · `commit.state_written*` · `commit.state_fsync` · `commit.state_link` · `commit.objects_fsync` · `commit.manifest_written` · `commit.manifest_fsync` · **`commit.link`** · `commit.tmp_unlink` · **`commit.commits_fsync`** · `step.side_effects` · `step.scratch_gc` · `step.control_applied` |
| worker | `w.hello` · `w.state_loaded` · `w.shard_computed` · `w.grad_written*` · `w.grad_link` · `w.done_sent` |

`*` marks a failpoint hit once per 64 KiB chunk or once per deleted file.

## 3. Failure table

Reading the columns:
- **Already changed** is what may already be on disk when the failure strikes.
- **Return** is how the system gets back to a valid state.
- **Residual** is the risk that remains.

| # | Trigger | Component / invariant at risk | Already changed | Detection | Response | Return | Residual |
|---|---|---|---|---|---|---|---|
| 1 | Worker SIGKILL during compute | worker / G5 | Maybe a tmp file in scratch/tmp | Pipe EOF, waitpid | Respawn; re-dispatch its shards | Next recovery or the step loop deletes tmp | None |
| 2 | Worker dies after publishing, before `done` | G4 | The grad file is published | EOF; the file exists | The coordinator reads the address anyway | Normal | None |
| 3 | Worker paused across a step or a coordinator restart (zombie) | G5 | Later publishes into `scratch/<old h>/` | Not needed: no reader selects an old address | Ignore; GC deletes it; EPIPE makes it exit | Normal | Wasted CPU |
| 4 | Lost, late or duplicate messages | G4 | None | Commit-hash mismatch or a duplicate s | Ignore; timeout re-dispatch | Normal | Latency |
| 5 | Coordinator SIGKILL before `commit.link` | G3 | Objects and tmp files; maybe the state object, fully published and fsynced | Recovery finds the same head t | Recompute step t, reusing scratch grads. The state object publish returns `Identical` | Recovery R6 deletes tmp | None |
| 6 | Coordinator SIGKILL between `commit.link` and `commit.commits_fsync` | G7 | C_{t+1} linked, not yet durable | Recovery's fsync (R3) makes it durable | Continue from t+1; re-emit side effects | Normal | F-power in this window can lose C_{t+1}. No reader has seen it (SPEC §3.2), so that is safe |
| 7 | Coordinator SIGKILL during recovery | G6 | Partial tmp, scratch or object GC | Next recovery | Repeat recovery (idempotent) | Normal | None |
| 8 | Two coordinators (lock bypassed, test-only) | G4, G5 | Both publish identical objects | Publish returns `Identical`, or a byte mismatch gives exit 4 | The loser either continues on identical bytes or halts on a mismatch. GC is disabled in this mode | Normal | With GC enabled this is unsafe (AR-3); hence I6 |
| 9 | Coordinator paused holding the lock | liveness | None | A new coordinator fails `try_lock` and exits 2 | The operator or harness kills the paused one | Normal after the kill | Manual step |
| 10 | ENOSPC or EIO while publishing state or a manifest | G3 | Partial tmp | The write returns an error | Abort the step, run GC under the lock, back off and retry up to 3 times, then exit 1 | tmp cleanup | Liveness only |
| 11 | ENOSPC in scratch | liveness | Partial tmp | The worker reports `io` | Same as #10 | - | - |
| 12 | Torn or corrupt scratch grad (power loss, bit flip) | G1 via I3 | A bad file at a final name | Header, length or payload hash mismatch | Delete it and recompute the shard | Normal | None |
| 13 | Corrupt state object of the head (bit rot) | G6 | - | R5 hash check | Exit 5, fail closed. `theseus repair` recomputes it from a retained ancestor and verifies the recorded hashes (SPEC 6b) | Operator action | Halt |
| 14 | Invalid commit record mid-chain | G3, G4 | - | R4 | Exit 5, fail closed; never truncate | Operator | Under the protocol this is impossible except through F-power or a bug, so it is a high-value alarm |
| 15 | Resume with a changed B, L, lr, T, seed or dataset | G9 | - | R2 genesis byte compare | Exit 2, with a fork hint | None needed | None |
| 16 | Worker binary with a different spec version | G9 | - | `hello` check | Kill that worker | - | - |
| 17 | Determinism bug: two executions of the same address produce different bytes | G1 | Both files kept (`.conflict.<pid>`) | Publish byte compare | Exit 4; diagnose with `trace` | Fix the bug; the run directory is evidence | Detected only if the work was duplicated (timeouts, crash reuse, duplicates prefer another kernel) or by the offline golden diff |
| 18 | Value fault in a single execution (SDC, bug in one kernel variant) | N8 | A wrong commit | Offline golden diff, or the math oracle | Report the first divergent t, field and shard | Fork from the last good commit | Contained only with optional dual execution |
| 19 | NaN or Inf in a loss, G or the update | N5 | None | Finite check before publish | Exit 3, the same t in every execution | - | Model problem |
| 20 | FTZ/DAZ or the rounding mode changed by a library or a signal handler | I9 | - | MXCSR assert | Abort the process (treated as a crash) | Normal recovery | None |
| 21 | Dataset file modified in place | G2 | - | Startup hash in `init`, coordinator and workers; checker re-hash | Exit 2 at startup; a mid-run change is caught by the checker | - | Mid-run modification goes undetected online (A-D1) |
| 22 | Power loss | G3, G6, G7 | Unfsynced data or metadata lost | Recovery validation | Same as #5 to #7 | - | Protocol enumerated (M4); **A-FS1 itself unverified** |
| 23 | Worker spawn failure or OOM kill | liveness | - | spawn error or exit status | Backoff; with 0 workers for 60 s, exit 1 | - | - |
| 24 | Every process killed at once | G6 | Any | Recovery | Same as #5 to #7 | - | None |
| 25 | Wall-clock jump | N13 | - | - | No effect: timeouts use the monotonic clock and no bit uses time | - | - |

## 4. What happens to in-flight work in each region of a step

| Crash lands in | Durable outcome | Recovered head | Work reused after recovery |
|---|---|---|---|
| Before any shard grad is published | Nothing | t | None |
| After some grads are published | Scratch grads for h_t | t | The valid grads; the rest are recomputed (possibly by a different kernel or W, which is the strongest G1 test) |
| After the state object is published, before `commit.link` | Object S_{t+1} | t | None. Recovery GC deletes the unreferenced object and the step recomputes it (identical bytes) |
| After `commit.link` | C_{t+1} | t+1 | - |

## 5. Security boundaries

- **Threat model.** A single trusted user on a local machine. No network listener exists. The coordinator talks only to children it exec'd, through pipes it created, so there is no authentication to get wrong.
- **File permissions.** `init` creates the run directory with mode 0700. Files are created with 0600 (umask enforced in code).
- **Input validation at trust boundaries.** Each item is rejected with exit 2 or 5, never a panic:
  - config: shape limits, L ∣ B, 1 ≤ L ≤ 4096, N < 2²⁴, steps ≤ 2³²;
  - dataset: length is a multiple of the record size, and the record count matches;
  - names from disk or messages: hex or decimal only;
  - messages: ≤ 4 KiB, schema-checked;
  - grad headers: lengths checked against shapes from R before any allocation.
- **Unsafe code.** Limited to AVX2 intrinsics inside `#[target_feature]` functions in theseus-bits, each with a scalar `*_ref` differential test. The rest of the codebase has no `unsafe`.
- **Secrets.** None exist. Logs contain no user data beyond paths.
- **Injection features.** Negative-control bugs and `--no-lock-unsafe` exist only with `--features inject`. CI checks that the release binary lacks the `inject` symbols.

## 6. Operational visibility

- **`log/events.jsonl`.**
  - Single writer: the coordinator. It is append-only, physical and untrusted.
  - Event kinds: `recovered{head, ms}`, `spawned{worker, pid, kernel, threads}`, `exited{worker, status}`, `dispatch{t, s, worker}`, `timeout{t, s}`, `grad_reused{t, s}`, `grad_rejected{t, s, reason}`, `publish_identical{name}`, `committed{t, step_ms, commit_ms, fsyncs}`, `gc{deleted}`, `alarm{code, detail}`.
- **Health signals worth watching.**
  - `commit_ms / step_ms`: the cost of exactness.
  - `publish_identical` count: duplicated work, and how many free determinism checks ran.
  - `grad_rejected`: corruption.
  - Restarts per hour.
- **Actionable alerts are exit codes.**
  - 4: determinism alarm. Stop and investigate with `trace`.
  - 5: store integrity. Hardware or a bug.
  - 3: non-finite. A model problem.
  - 2: refused. A config, lock or spec mismatch.
- **`theseus status`** is a protocol reader: it fsyncs and then reads. It is safe to run at any time.
