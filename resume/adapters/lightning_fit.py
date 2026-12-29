"""Lightning Trainer: ModelCheckpoint every K steps, then fit(ckpt_path=...).

mode default:  torch DataLoader.
mode stateful: torchdata StatefulDataLoader, as Lightning's docs ask for a mid-epoch resume.
"""
import os

import lightning as L
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from torch.nn.functional import cross_entropy
from torch.utils.data import DataLoader
from torchdata.stateful_dataloader import StatefulDataLoader

import common
from common import K


def main():
    a = common.args()
    L.seed_everything(0, workers=True, verbose=False)

    class Module(L.LightningModule):
        def __init__(self):
            super().__init__()
            self.net = common.model()

        def training_step(self, batch, _):
            common.log(a.ids, self.global_step + 1, self.global_rank, batch["id"])
            return cross_entropy(self.net(batch["x"]), batch["y"])

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.1, momentum=0.9)

    class Hold(L.Callback):
        def on_train_batch_start(self, trainer, module, batch, batch_idx):
            # the first batch after step K: ModelCheckpoint has written step K by now
            if trainer.global_step == K and a.phase == "victim":
                assert os.path.exists(path), path
                common.saved(K, a.phase, trainer.global_rank)

    path = os.path.join(a.ckpt, "step=%d.ckpt" % K)
    kind = StatefulDataLoader if a.mode == "stateful" else DataLoader
    loader = kind(common.Ids(), batch_size=a.bs, shuffle=bool(a.shuffle), num_workers=a.workers)
    module = Module()
    trainer = L.Trainer(
        accelerator="cpu", devices=a.world, strategy="ddp" if a.world > 1 else "auto", max_epochs=1,
        accumulate_grad_batches=a.accum, logger=False, enable_progress_bar=False, enable_model_summary=False,
        num_sanity_val_steps=0, default_root_dir=a.ckpt,
        callbacks=[ModelCheckpoint(dirpath=a.ckpt, filename="{step}", every_n_train_steps=K, save_top_k=-1), Hold()])
    trainer.fit(module, loader, ckpt_path=path if a.phase == "resume" else None, weights_only=False)
    common.done(module.net, trainer.global_rank)


if __name__ == "__main__":
    main()
