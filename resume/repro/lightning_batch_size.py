"""Lightning with StatefulDataLoader: resuming mid-epoch with a larger batch size ends the epoch early.

    pip install torch lightning==2.6.6 torchdata==0.11.0
    python lightning_batch_size.py
"""
import os
import subprocess
import sys
import tempfile
from collections import Counter

import lightning as L
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from torchdata.stateful_dataloader import StatefulDataLoader

N, STEPS = 192, 6


class Model(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Linear(1, 1)

    def training_step(self, batch, _):
        print(*batch.tolist(), flush=True)
        return self.weight(batch.float()[:, None] / N).sum()

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.01)


class Stop(L.Callback):
    def on_train_batch_start(self, trainer, module, batch, batch_idx):
        if trainer.global_step == STEPS:  # ModelCheckpoint has written step 6
            os._exit(0)


def child(phase, folder, batch_size):
    callbacks = [ModelCheckpoint(dirpath=folder, filename="{step}", every_n_train_steps=STEPS, save_top_k=-1)]
    trainer = L.Trainer(accelerator="cpu", devices=1, max_epochs=1, logger=False, enable_progress_bar=False,
                        callbacks=callbacks + ([Stop()] if phase == "save" else []))
    trainer.fit(Model(), StatefulDataLoader(list(range(N)), batch_size=batch_size),
                ckpt_path=os.path.join(folder, "step=%d.ckpt" % STEPS) if phase == "resume" else None,
                weights_only=False)


def run(*args):
    out = subprocess.run([sys.executable, __file__, *map(str, args)], capture_output=True, text=True, check=True)
    return [int(x) for line in out.stdout.splitlines() for x in line.split() if x.isdigit() and line[0].isdigit()]


if __name__ == "__main__":
    if len(sys.argv) > 1:
        child(sys.argv[1], sys.argv[2], int(sys.argv[3]))
        sys.exit(0)
    for new_batch_size in (16, 4):
        folder = tempfile.mkdtemp()
        seen = Counter(run("save", folder, 8) + run("resume", folder, new_batch_size))
        print("batch 8 -> %-2d  never trained: %-3d trained twice: %d" % (
            new_batch_size, N - len(seen), sum(c - 1 for c in seen.values())))
