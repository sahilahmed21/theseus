# Resume check: does your training run survive a resume?

Status: approved and built, 2026-12-30. Measured results are in `resume/RESULTS.md`; section 3 records what was known before the build.

## 1. Intent

One command stops a training run, resumes it with changed settings, and reports which samples were lost or trained twice. It runs the same test on each training tool and publishes the results.

Why (to be confirmed): Theseus shows how to make resume correct. This shows that the problem exists in tools people use, which gives the project a reason to matter.

## 2. Goals and limits

Goals:

1. One command reproduces every published cell on a CPU laptop.
2. Every cell is measured from what the training code actually consumed.
3. Each confirmed silent failure has a single-file reproduction that a maintainer can run.
4. The repo leads with the results. The Rust runtime is the strict reference behind them.

Not goals: GPUs, multi-node clusters, model quality, speed, a hosted service, a package on PyPI.

The project has failed, even if it runs, when:

- a tool is called broken for behaviour its documentation rules out,
- a published cell cannot be reproduced by the command,
- a number is copied from an earlier study without a harness here.

## 3. What is known today

| Claim | Evidence in this repo |
| --- | --- |
| HF Trainer: batch size change skips or repeats samples | `research/experiments/compare_hf.py`, `research/results/comparison.md` |
| torchtitan: tokens per microbatch change skips or repeats tokens | `research/experiments/compare_titan.py`, same results file |
| Accelerate loses 48, repeats 24 | none, must be reproduced |
| Lightning loses 48 of 128 | none, must be reproduced |
| torchdata `StatefulDataLoader` is correct both ways | none, must be reproduced |
| Same behaviour on development versions | none, must be reproduced |
| HF datasets crash, fixed by PR 9351 | PR confirmed merged 2026-12-14; the crash itself not reproduced |

Theseus itself refuses to resume with a changed batch size (exit 2). Its result is "refuses", not "correct".

### Related work

- **Plumbline** (arXiv:2611.13393). Its save-and-resume check compares each rank's state after the resumed load with the state right after the save. A text search of the PDF found no process kill and no mention of batch size. It says it "will release Plumbline as open source". These are findings from a text search, not a full reading.
- **resumecheck** (github.com/zq9hlt0/resumecheck). Compares resumed and uninterrupted trajectories. No stars on 2026-12-30. It holds the name `resumecheck` on PyPI.
- **Upstream reports nearby.** `huggingface/accelerate#4330` (shuffle order not restored, closed), `Lightning-AI/pytorch-lightning#22366` (open, epoch skipped), `KempnerInstitute/KempnerForge#314` (saved loader state has a batch count and no batch size). The idea that resume can move the data position is not new.

What this project adds: real kills, changed settings on resume, a count of samples lost and repeated, the same test on several tools, and published results.

## 4. Approaches considered

| Approach | Gains | Costs | Decision |
| --- | --- | --- | --- |
| A. Log consumed sample ids, judge from the logs | Works on any tool, sees data position errors, survives a batch size change | One adapter per tool | **Chosen** |
| B. Compare checkpoint state before and after load | No data logging | Cannot see a data position that is restored faithfully and then misread | Rejected |
| C. Compare loss or weights with an uninterrupted run | Small to build | After a batch size change they differ for valid reasons | Used only for the unchanged control |

## 5. Design

### 5.1 One trial

1. **Reference run.** Train one epoch without interruption. Record sample ids and the final state hash.
2. **Victim run.** Same settings. When the checkpoint at step K is complete, send SIGKILL to the process group.
3. **Resumed run.** A new process resumes from that checkpoint with one setting changed, and finishes the epoch.
4. **Judge.** The ids consumed up to step K plus the ids consumed after resume must equal the dataset, each id once. Ids the victim logged after step K are discarded, since that work is lost with the process.

The dataset has 192 samples, divisible by every batch size used. Each sample carries its own id. Each trial runs shuffled (fixed seed) and unshuffled.

### 5.2 Settings changed on resume

| Column | Change |
| --- | --- |
| control | nothing; final state must equal the reference bit for bit |
| batch x2 | 8 to 16 |
| batch /2 | 8 to 4 |
| accumulation | 1 to 2 |
| loader workers | 0 to 2, and 2 to 0 |
| processes | 2 to 1, and 1 to 2 (CPU, gloo) |

Two more controls resume unchanged at 2 loader workers and at 2 processes, the starting points of the "from 2" columns.

If the control column of a tool is not exact, no other cell of that tool is published until the reason is understood.

### 5.3 Verdicts

| Verdict | Meaning |
| --- | --- |
| exact | control only: same final state bits |
| correct | every sample once |
| loses N / repeats N | counts from the id logs |
| refuses | the resume stops with an error that names the change |
| crashes | the resume fails for another reason |
| not applicable | the tool has no such setting, with the reason |

A cell also records whether a warning about the change was printed, and whether the tool's documentation says the change is unsupported, with the quoted line. An unsupported change that passes silently is still reported, and worded that way.

### 5.4 Tools in the first release

HF Trainer, Accelerate, Lightning (with `StatefulDataLoader`, and with its default loader), torchdata in a plain loop, torchtitan, Theseus.

Each runs twice: the pinned latest release and a pinned development commit. TorchFT stays in the research notes: it has no checkpoint on disk, so this test does not apply.

### 5.5 Controls on the judge

- `adapters/control.py --mode broken` skips `steps * new_batch_size` samples on purpose. The judge must report the exact loss.
- `adapters/control.py --mode correct` saves the number of consumed samples. The judge must report `correct` in every column.

Both run in CI. A judge that misses the planted bug fails the build.

### 5.6 Layout

```
resume/
  check.py          one command: run trials, write results
  judge.py          logs in, verdicts out; imports no training library
  adapters/         one child script and one pinned requirements file per tool
  results/          one JSON per tool and version, with raw id counts
  RESULTS.md        generated table, never edited by hand
  repro/            one single-file script per reported failure
```

Usage:

```
python3 resume/check.py              # every tool, every column
python3 resume/check.py accelerate   # one tool
```

Each tool gets its own virtual environment, built by `uv` from the pinned file, because their versions conflict.

### 5.7 Adapter contract

An adapter is a child script that uses the tool's own documented save and resume calls, with no workaround added.

- Arguments: checkpoint directory, id log prefix, batch size, accumulation, loader workers, resume or not.
- Writes one JSON line per step and rank: `{"step": 3, "rank": 0, "ids": [...]}`, flushed before the optimizer step.
- Prints `CKPT <step>` after a save returns, and `STATE <sha256>` at the end.

The parent owns the kill and the verdict. Warnings from the resumed process are stored word for word.

### 5.8 Publishing

`RESULTS.md` and the top of the README hold the table, with versions and the date. The portfolio entry links to it. A weekly GitHub Actions job reruns the matrix and fails when a cell differs from the committed result, so the page cannot go stale unnoticed.

## 6. Execution

Work happens on a branch `resume-check`, with one local commit per step. Nothing is pushed, published or filed without a separate approval.

| Step | Work | Done when |
| --- | --- | --- |
| 0. Reproduce | Judge, controls, and the Accelerate, Lightning and torchdata adapters; batch columns only | Controls behave; each unverified row in section 3 is confirmed or struck |
| 1. Gate | Report the table as measured; check docs and upstream issues for each failure | Decision to continue |
| 2. Full matrix | HF Trainer, torchtitan and Theseus adapters; remaining columns; development versions | Every cell filled; each trial run twice with the same result |
| 3. Publish | `RESULTS.md`, README rewrite, CI job, portfolio entry | A fresh clone reproduces the table; push approved |
| 4. Upstream | One reproduction and draft issue per silent failure, then small fixes | Each one reviewed and approved before it is sent |

Step 4 follows each project's contribution rules, including any rule on disclosing tool assistance.

## 7. Risks

| Risk | Response |
| --- | --- |
| The unverified rows do not reproduce | Step 1 gate. The claim shrinks to what was measured |
| The behaviour is documented | Quote it in the cell; report the missing warning, not a bug |
| Fixed upstream before publishing | Keep the row with both versions; a fix is a result |
| Plumbline is released and covers this | Cite it; the public cross-tool table is the part that remains |
| Lightning's loader prefetch shifts the saved position | The control column catches it; find the cause before publishing that row |

## 8. Left to the implementation

- How the Theseus adapter gets consumed ids (`theseus trace` or the commit records). If ids are recomputed and not observed, the cell says so.
- Which warning texts count as "about the change". The list is stored beside the results.
- The model in each adapter: small, seeded, with dropout off.
