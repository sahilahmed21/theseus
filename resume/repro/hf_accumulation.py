"""HF Trainer: resuming with a new gradient_accumulation_steps skips samples, silently.

    pip install torch transformers==5.27.1 accelerate==1.16.0
    python hf_accumulation.py
"""
import os
import subprocess
import sys
import tempfile
from collections import Counter

import torch
from transformers import Trainer, TrainerCallback, TrainingArguments

N, STEPS = 192, 6


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Linear(1, 1)

    def forward(self, x):
        print("IDS", *x.tolist(), flush=True)
        return {"loss": self.weight(x.float()[:, None] / N).sum()}


class Stop(TrainerCallback):
    def on_save(self, args, state, control, **kwargs):
        os._exit(0)


def child(phase, folder, accumulation):
    args = TrainingArguments(output_dir=folder, num_train_epochs=1, per_device_train_batch_size=8, use_cpu=True,
                             gradient_accumulation_steps=accumulation, save_strategy="steps", save_steps=STEPS,
                             train_sampling_strategy="sequential", remove_unused_columns=False, report_to="none",
                             disable_tqdm=True)
    trainer = Trainer(model=Model(), args=args, train_dataset=[{"x": torch.tensor(i)} for i in range(N)],
                      callbacks=[Stop()] if phase == "save" else [])
    trainer.train(resume_from_checkpoint=os.path.join(folder, "checkpoint-%d" % STEPS) if phase == "resume" else None)


def run(*args):
    out = subprocess.run([sys.executable, __file__, *map(str, args)], capture_output=True, text=True, check=True)
    return [int(x) for line in out.stdout.splitlines() if line.startswith("IDS ") for x in line.split()[1:]]


if __name__ == "__main__":
    if len(sys.argv) > 1:
        child(sys.argv[1], sys.argv[2], int(sys.argv[3]))
        sys.exit(0)
    for accumulation in (1, 2):
        folder = tempfile.mkdtemp()
        seen = Counter(run("save", folder, 1) + run("resume", folder, accumulation))
        print("accumulation 1 -> %d  never trained: %-3d trained twice: %d" % (
            accumulation, N - len(seen), sum(c - 1 for c in seen.values())))
