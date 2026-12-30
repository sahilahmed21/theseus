#!/usr/bin/env python3
"""Writes resume/RESULTS.md from resume/results. The file is never edited by hand."""
import json
import os
import sys

from check import COLUMNS, ROOT, TOOLS

# table -> its columns. A changed-setting column is read against the unchanged resume it starts from.
TABLES = {
    "Unchanged resume (the controls)": ["control", "control 2 workers", "control 2 processes"],
    "Batch size or accumulation changed": ["batch x2", "batch /2", "accumulation 1 to 2"],
    "Loader workers or processes changed": ["workers 0 to 2", "workers 2 to 0", "processes 2 to 1", "processes 1 to 2"],
}
STARTS_FROM = {"workers 2 to 0": "control 2 workers", "processes 2 to 1": "control 2 processes"}

NAMES = {
    "torchdata": "torchdata `StatefulDataLoader`, plain loop",
    "accelerate-skip_first_batches": "Accelerate, `skip_first_batches`",
    "accelerate-stateful": "Accelerate, `use_stateful_dataloader`",
    "accelerate-skip_first_batches+seedable": "Accelerate, `skip_first_batches`, seedable sampler",
    "accelerate-stateful+seedable": "Accelerate, `use_stateful_dataloader`, seedable sampler",
    "lightning-default": "Lightning, `DataLoader`",
    "lightning-stateful": "Lightning, `StatefulDataLoader`",
    "hf_trainer": "HF Trainer",
    "torchtitan-unpacked": "torchtitan, unpacked",
    "torchtitan-packed": "torchtitan, packed",
    "theseus": "Theseus (this repo)",
}
NOTES = """## Why each row does what it does

Read from the installed source of the versions above.

- **Accelerate, both resume paths.** `skip_first_batches` skips a number of batches, so a new batch size moves
  the position. The stateful path does too: Accelerate wraps the batch sampler in its own class, which saves no
  state, so `torchdata` falls back to skipping the saved number of batches. The `skip_first_batches` docstring says
  it "Should not be used if the original dataloader is a `StatefulDataLoader`" and says nothing about batch size.
- **Accelerate, shuffle on, default sampler.** The resumed run draws another permutation, so even an unchanged
  resume is not exact. Reported as [accelerate#4330](https://github.com/huggingface/accelerate/issues/4330), closed
  in a move to a new issue process without a merged fix. `use_seedable_sampler=True` avoids it.
- **Lightning, `StatefulDataLoader`.** The loader position is right. The Trainer also restores its own count of
  6 batches done and counts it against the new epoch length, so a shorter epoch ends early.
- **Lightning and Accelerate, shuffled data with 2 workers or 2 processes.** Even the unchanged resume is not exact.
  See [pytorch-lightning#22370](https://github.com/Lightning-AI/pytorch-lightning/pull/22370) (open) and
  [accelerate#4204](https://github.com/huggingface/accelerate/issues/4204) (closed in the same issue-process move).
- **Process count changes.** The frameworks count batches or samples per process, so a new process count moves the
  position. For Lightning with `StatefulDataLoader` the loss and repeats together were measured but not traced to a
  line.
- **Lightning, `DataLoader`.** A plain loader cannot resume in the middle of an epoch. Lightning warns:
  "your dataloader is not resumable. This can cause unreliable results".
- **HF Trainer.** Skips `saved step x accumulation` batches at the current batch size. After a batch size change it
  warns that the arguments differ from `trainer_state.json`; after an accumulation change it says nothing. The
  `ignore_data_skip` docstring promises "exact continuation" when it is off.
- **torchdata.** The loader state holds a sample count, so batch size and accumulation changes are safe.
  `StatefulDistributedSampler` holds a per-process count and no process count, so a new world size moves the
  position. Its README says `load_state_dict` requires the same `num_workers`; that is why those cells fail.
- **torchtitan.** The position is exact for unpacked data. With packing, the offset after a resume equals the new
  microbatch size minus the old one. Counts are word tokens; the loader's own tokens also include BOS and EOS.
- **Theseus.** Batch size is part of the run's identity, and a changed one is refused before anything runs.
  Changing the number of worker processes is allowed.
"""


def text(cell):
    name = cell["verdict"]
    if name == "not applicable":
        return "n/a"
    if name == "not exact" and (cell.get("lost") or cell.get("repeated")):
        name += " (%s)" % ", ".join("%s %d" % (w, cell[k]) for w, k in (("loses", "lost"), ("repeats", "repeated")) if cell[k])
    if name not in ("exact", "correct", "refuses") and cell.get("warned"):
        name += ", warns"
    return name if name in ("exact", "correct", "refuses") else "**%s**" % name


def combined(cell, control=None):
    """One table cell for the unshuffled and shuffled trials.

    Where the unchanged resume (`control`) already fails, the change cannot be blamed: the cell shows a dagger.
    """
    texts = []
    for key in ("shuffle=0", "shuffle=1"):
        got = cell.get(key)
        if got is None or got["verdict"] == "not applicable":
            texts.append(None)
        elif control is not None and control.get(key, {}).get("verdict") not in (None, "exact", "not applicable"):
            texts.append("\u2020")
        else:
            texts.append(text(got))
    plain, shuffled = texts
    if plain is None:
        return shuffled or "n/a"
    return plain if shuffled in (plain, None) else "%s / shuffled: %s" % (plain, shuffled)


def load(directory):
    out = {}
    for tool in TOOLS:
        path = os.path.join(directory, tool + ".json")
        if tool in NAMES and os.path.exists(path):
            with open(path) as f:
                out[tool] = json.load(f)
    return out


def table(results, columns):
    lines = ["| Tool | " + " | ".join(columns) + " |", "| --- |" + " --- |" * len(columns)]
    for tool, result in results.items():
        cells = result["cells"]
        row = []
        for column in columns:
            control = None if column.startswith("control") else cells.get(STARTS_FROM.get(column, "control"))
            row.append(combined(cells[column], control) if column in cells else "not run")
        lines.append("| %s | %s |" % (NAMES[tool], " | ".join(row)))
    return "\n".join(lines)


def tables(results, level):
    return "\n\n".join("%s %s\n\n%s" % (level, title, table(results, columns)) for title, columns in TABLES.items())


def versions(results):
    seen = {}
    for result in results.values():
        for package, version in result["versions"].items():
            seen.setdefault(package, set()).add(version)
    return ", ".join("%s %s" % (p, " and ".join(sorted(v))) for p, v in sorted(seen.items()))


def render(root=ROOT):
    release = load(os.path.join(root, "results"))
    dev = load(os.path.join(root, "results", "dev"))
    date = max(r["date"] for r in release.values())
    out = """# Does your training run survive a resume?

Generated by `resume/report.py`. Measured %s on CPU.

Each cell is one epoch: train, checkpoint after step 6, SIGKILL, resume in a new process with one setting
changed. The count is of samples trained twice or never, out of 192 (torchtitan: of 1536 word tokens), taken
from the ids the training step logged. Every trial ran twice with the same result.

- **control**: nothing changed. "exact" means the same final weights, bit for bit, as an uninterrupted run.
- **correct**: every sample trained once. **refuses**: the resume stops and says why.
- **warns**: the resumed process printed a warning about the change. A bold cell without it was silent.
- A cell with two values differs between unshuffled and shuffled data.
- \u2020 the unchanged resume already fails for that data order, so a loss here cannot be blamed on the change.

%s

Versions: %s.

""" % (date, tables(release, "##"), versions(release))
    if dev:
        out += "## Development versions\n\nThe same trials on pinned `main` commits.\n\n%s\n\nVersions: %s.\n\n" % (
            tables(dev, "###"), versions(dev))
    out += NOTES
    out += """
## Run it

```sh
resume/setup.sh
python3 resume/check.py
python3 resume/report.py
```

`resume/results/` holds the counts and the warning text of every trial.
"""
    return out


def differences(fresh):
    """Cells of a fresh run that disagree with the committed ones: what the weekly job fails on."""
    committed, out = load(os.path.join(ROOT, "results")), []
    measured = load(fresh)
    for tool, result in committed.items():
        for column, trials in result["cells"].items():
            for trial, cell in trials.items():
                got = measured.get(tool, {}).get("cells", {}).get(column, {}).get(trial, {}).get("verdict")
                if got != cell["verdict"]:
                    out.append("%s, %s, %s: committed %s, now %s" % (tool, column, trial, cell["verdict"], got))
    return out


if __name__ == "__main__":
    if sys.argv[1:2] == ["--compare"]:
        changed = differences(sys.argv[2])
        print("\n".join(changed) or "every cell matches the committed results")
        sys.exit(1 if changed else 0)
    with open(os.path.join(ROOT, "RESULTS.md"), "w") as f:
        f.write(render())
    sys.exit(0)
