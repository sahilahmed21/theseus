"""Hugging Face Trainer: save_strategy="steps", then train(resume_from_checkpoint=<dir>)."""
import os

import torch
from torch.nn.functional import cross_entropy
from transformers import Trainer, TrainerCallback, TrainingArguments

import common
from common import K


def main():
    a = common.args()

    class Module(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = common.model()
            self.state = None

        def forward(self, id, x, y):
            common.log(a.ids, self.state.global_step + 1, a.rank, id)
            return {"loss": cross_entropy(self.net(x), y)}

    class Hold(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            if state.global_step == K and a.phase != "resume":
                common.saved(K, a.phase, a.rank)

    args = TrainingArguments(
        output_dir=a.ckpt, num_train_epochs=1, per_device_train_batch_size=a.bs,
        gradient_accumulation_steps=a.accum, save_strategy="steps", save_steps=K, seed=0, use_cpu=True,
        report_to="none", disable_tqdm=True, dataloader_num_workers=a.workers, remove_unused_columns=False,
        train_sampling_strategy="random" if a.shuffle else "sequential", label_names=["y"])
    module = Module()
    trainer = Trainer(model=module, args=args, train_dataset=common.Ids(), callbacks=[Hold()])
    module.state = trainer.state
    resume = os.path.join(a.ckpt, "checkpoint-%d" % K) if a.phase == "resume" else None
    trainer.train(resume_from_checkpoint=resume)
    common.done(module.net, a.rank)


if __name__ == "__main__":
    main()
