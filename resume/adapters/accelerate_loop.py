"""Accelerate, resumed the way examples/by_feature/checkpointing.py (v1.16.0) does it.

mode skip_first_batches: the checkpoint folder is step_<batches>; resume skips that many batches.
mode stateful:           DataLoaderConfiguration(use_stateful_dataloader=True); load_state restores the loader.
+seedable:               either mode with use_seedable_sampler=True.
"""
import os

import torch
from accelerate import Accelerator
from accelerate.utils import DataLoaderConfiguration, set_seed
from torch.nn.functional import cross_entropy
from torch.utils.data import DataLoader

import common
from common import K


def main():
    a = common.args()
    stateful, seedable = a.mode.startswith("stateful"), a.mode.endswith("+seedable")
    accelerator = Accelerator(cpu=True, gradient_accumulation_steps=a.accum,
                              dataloader_config=DataLoaderConfiguration(use_stateful_dataloader=stateful,
                                                                        use_seedable_sampler=seedable))
    set_seed(0)
    loader = DataLoader(common.Ids(), batch_size=a.bs, shuffle=bool(a.shuffle), num_workers=a.workers)
    model = common.model()
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    model, opt, loader = accelerator.prepare(model, opt, loader)

    overall_step = 0  # batches, as the example counts them
    active = loader
    if a.phase == "resume":
        path = os.path.join(a.ckpt, max(os.listdir(a.ckpt), key=lambda d: int(d.split("_")[1])))
        accelerator.load_state(path)
        resume_step = int(os.path.basename(path).replace("step_", ""))
        starting_epoch = resume_step // len(loader)
        resume_step -= starting_epoch * len(loader)
        overall_step = resume_step
        if starting_epoch:
            active = []
        elif not stateful:
            active = accelerator.skip_first_batches(loader, resume_step)

    updates = 0
    for batch in active:
        common.log(a.ids, updates + 1 if a.phase != "resume" else K + 1 + updates, a.rank, batch["id"])
        with accelerator.accumulate(model):
            accelerator.backward(cross_entropy(model(batch["x"]), batch["y"]))
            opt.step()
            opt.zero_grad()
        overall_step += 1
        if accelerator.sync_gradients:
            updates += 1
            if updates == K and a.phase != "resume":
                accelerator.save_state(os.path.join(a.ckpt, "step_%d" % overall_step))
                accelerator.wait_for_everyone()
                common.saved(K, a.phase, a.rank)
    accelerator.wait_for_everyone()
    common.done(accelerator.unwrap_model(model), a.rank)
    accelerator.end_training()


if __name__ == "__main__":
    main()
