"""A plain PyTorch loop over torchdata's StatefulDataLoader, saving and loading its state_dict."""
import os

import torch
from torch.nn.functional import cross_entropy
from torchdata.stateful_dataloader import StatefulDataLoader
from torchdata.stateful_dataloader.sampler import StatefulDistributedSampler

import common
from common import K


def main():
    a = common.args()
    if a.world > 1:
        torch.distributed.init_process_group("gloo")
    data = common.Ids()
    sampler = StatefulDistributedSampler(data, num_replicas=a.world, rank=a.rank, shuffle=bool(a.shuffle), seed=0)
    loader = StatefulDataLoader(data, batch_size=a.bs, sampler=sampler, num_workers=a.workers)
    model = common.model()
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    path = os.path.join(a.ckpt, "ck.pt")
    step = 0
    if a.phase == "resume":
        ck = torch.load(path, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        loader.load_state_dict(ck["loader"])
        step = ck["step"]

    def update():
        opt.step()
        opt.zero_grad()
        if step == K and a.phase != "resume":
            if a.rank == 0:
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "loader": loader.state_dict(),
                            "step": step}, path)
            if a.world > 1:
                torch.distributed.barrier()
            common.saved(step, a.phase, a.rank)

    micro = 0
    for batch in loader:
        common.log(a.ids, step + 1, a.rank, batch["id"])
        (cross_entropy(model(batch["x"]), batch["y"]) / a.accum).backward()
        micro += 1
        if micro == a.accum:
            step, micro = step + 1, 0
            update()
    if micro:
        step += 1
        update()
    common.done(model, a.rank)
    if a.world > 1:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
