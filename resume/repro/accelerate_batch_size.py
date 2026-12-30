"""Accelerate: resuming mid-epoch with a new batch size loses samples, silently, through both resume paths.

    pip install torch accelerate==1.16.0 torchdata==0.11.0
    python accelerate_batch_size.py
"""
import subprocess
import sys
import tempfile
from collections import Counter

import torch
from accelerate import Accelerator
from accelerate.utils import DataLoaderConfiguration
from torch.utils.data import DataLoader

N, STEPS = 192, 6


def child(phase, folder, batch_size, stateful):
    accelerator = Accelerator(cpu=True, dataloader_config=DataLoaderConfiguration(use_stateful_dataloader=stateful))
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    loader = DataLoader(list(range(N)), batch_size=batch_size)
    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)
    if phase == "resume":
        accelerator.load_state(folder)
        if not stateful:
            loader = accelerator.skip_first_batches(loader, STEPS)
    for step, batch in enumerate(loader, 1):
        print(*batch.tolist())
        if phase == "save" and step == STEPS:
            accelerator.save_state(folder)
            return


def run(*args):
    out = subprocess.run([sys.executable, __file__, *map(str, args)], capture_output=True, text=True, check=True)
    return [int(x) for x in out.stdout.split()]


if __name__ == "__main__":
    if len(sys.argv) > 1:
        child(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4] == "True")
        sys.exit(0)
    for stateful in (False, True):
        for new_batch_size in (16, 4):
            folder = tempfile.mkdtemp()
            seen = Counter(run("save", folder, 8, stateful) + run("resume", folder, new_batch_size, stateful))
            print("%-24s batch 8 -> %-2d  never trained: %-3d trained twice: %d" % (
                "use_stateful_dataloader" if stateful else "skip_first_batches", new_batch_size,
                N - len(seen), sum(c - 1 for c in seen.values())))
