# Resume check implementation plan

**Goal:** `python3 resume/check.py` kills and resumes six training tools with changed settings and writes the table of samples lost and repeated.

**Design:** [RESUME_CHECK.md](RESUME_CHECK.md). Approved 2026-12-30.

**Shape:** one child script per tool logs the sample ids it trains on. A stdlib-only parent kills, resumes, and judges from the logs. Each tool has its own hash-pinned environment under `resume/.venvs/`.

**Stack:** Python 3.12, `uv`, PyTorch 2.16.0 CPU, `unittest`.

## Constraints

- CPU only. No network during trials (`HF_HUB_OFFLINE=1`).
- `judge.py` and `check.py` import the standard library only.
- Adapters use each tool's documented save and resume calls, with no workaround added.
- `lightning` is pinned to 2.6.6 with hashes. 2.6.2 and 2.6.3 were malicious releases.
- Dataset: 192 samples. Batch size 8. Checkpoint after optimizer step K = 6.
- Local commits on branch `resume-check`. No push, no upstream issue or PR without approval.

## Review focus

1. The resumed run exits 0 but logs nothing: the verdict must be `loses`, never `correct`.
2. The victim dies before `CKPT`: the trial is a harness error, not a tool verdict.
3. A kill leaves child processes of a multi-process run alive: the whole process group is killed and reaped.
4. A loader prefetches past step K: ids are logged when trained, not when loaded.
5. A tool is not installed: the run fails for that tool with the install command, and other tools still run.

## Task 1: judge

**Files:** create `resume/judge.py`, `resume/test_judge.py`.

**Produces:**

```python
def verdict(n, k, victim_rows, resumed_rows, returncode, stderr, control_state=None, state=None) -> dict
# rows: list of {"step": int, "rank": int, "ids": list[int]}
# returns {"verdict": str, "lost": int, "repeated": int, "warned": bool, "warnings": list[str]}
```

- [ ] Write tests: `test_every_sample_once_is_correct`, `test_lost_and_repeated_are_counted`, `test_victim_rows_after_k_are_discarded`, `test_empty_resume_log_is_a_loss`, `test_error_naming_the_change_is_refuses`, `test_other_error_is_crashes`, `test_control_needs_same_state`.
- [ ] Run `python3 -m unittest resume/test_judge.py`. Expect import failure.
- [ ] Implement. Verdict strings: `exact`, `not exact`, `correct`, `loses N`, `repeats N`, `loses N, repeats M`, `refuses`, `crashes`. A warning counts when a stderr line contains `warn` and one of `batch`, `worker`, `world`, `accumul`, `resum`, `state`, `dataloader`.
- [ ] Run again. Expect all pass. Commit `feat(resume): judge from consumed sample ids`.

## Task 2: parent and controls

**Files:** create `resume/check.py`, `resume/adapters/common.py`, `resume/adapters/correct.py`, `resume/adapters/broken.py`, `resume/test_controls.py`.

**Consumes:** `judge.verdict`.

**Produces:** the adapter contract.

```text
python adapters/<name>.py --ckpt DIR --ids PREFIX --bs 8 --accum 1 --workers 0 --shuffle 0|1 --phase ref|victim|resume [--mode NAME]
rows go to PREFIX.r<rank>.jsonl; stdout: "CKPT 6" after the save, then the victim sleeps; "STATE <sha256>" at the end
```

```python
# adapters/common.py
def args() -> argparse.Namespace
class Ids(torch.utils.data.Dataset)          # item i -> {"id": i, "x": seeded tensor, "y": i % 4}
def model() -> torch.nn.Module               # seeded, no dropout
def log(prefix, step, rank, ids) -> None     # one flushed JSON line
def saved(step, phase) -> None               # prints CKPT, sleeps when phase == "victim"
def state_hash(module) -> str
```

- [ ] `test_controls.py`: run `check.py correct broken` and assert from its JSON: `correct` is `exact` in control and `correct` in every other column; `broken` with batch x2 is `loses 48`, with batch /2 is `repeats 24`.
- [ ] Implement `check.py [tool ...] [--columns ...]`: columns are `(before, after)` settings; `control`, `batch x2` (8 to 16), `batch /2` (8 to 4), `accumulation` (1 to 2), `workers 0 to 2`, `workers 2 to 0`, `processes 2 to 1`, `processes 1 to 2`. Each trial runs shuffled and unshuffled, twice each; differing repeats are an error. Writes `resume/results/<tool>.json` with versions, raw counts and warnings.
- [ ] Run the test. Expect pass. Commit `feat(resume): kill and resume harness with planted-bug control`.

## Task 3: torchdata, Accelerate, Lightning

**Files:** create `resume/adapters/{torchdata_loop,accelerate_,lightning_}.py`.

Modes: torchdata `default`; Accelerate `skip_first_batches` (the documented example) and `stateful`; Lightning `stateful` and `default`.

- [ ] Write one adapter, run `check.py <tool> --columns control,"batch x2","batch /2"`, confirm the control is `exact` (or explain why not from the tool's own code), commit. Repeat for each.
- [ ] Gate report: which claimed cells hold (Accelerate lose 48 and repeat 24, Lightning lose 48, torchdata correct), with the mechanism read from installed source. A cell that does not hold is struck.

## Task 4: HF Trainer, torchtitan, Theseus

**Files:** create `resume/adapters/{hf_trainer,titan,theseus}.py` and their `.in` and `.txt` files. Reuse the launch and resume code of `research/experiments/compare_hf.py` and `compare_titan.py`.

- [ ] Each: write, run the control, run the batch columns, commit.
- [ ] Theseus reports `refuses` for a changed batch size and `exact` for a changed worker count. Say whether its ids are observed or recomputed.

## Task 5: full matrix and development versions

- [ ] Run every column for every tool. Settings a tool lacks become `not applicable` with a reason.
- [ ] Add `resume/adapters/dev-*.in` pinning `accelerate` and `lightning` to a `main` commit, and rerun those rows.
- [ ] Commit results.

## Task 6: publish locally

**Files:** `resume/report.py` (writes `resume/RESULTS.md` from the JSON), `resume/repro/*.py`, `README.md`, `.github/workflows/resume.yml`.

- [ ] `test_report.py`: the committed `RESULTS.md` equals what `report.py` generates.
- [ ] One single-file reproduction per silent failure, each run once from a clean environment.
- [ ] README leads with the table; the runtime follows as the strict reference.
- [ ] Workflow: weekly and on changes under `resume/`; controls first; fails on a changed cell.
- [ ] Fresh clone run of `check.py`. Commit. Ask before pushing.

## Task 7: upstream and portfolio

- [ ] For each silent failure: search docs and issues, draft the issue text into `resume/repro/<tool>.md`. Send nothing without approval.
- [ ] After the push is approved: update the portfolio entry.
