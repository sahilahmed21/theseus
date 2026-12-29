"""Controls for the judge, as a plain PyTorch loop.

mode correct: the checkpoint records how many samples were consumed. Every column must pass.
mode broken:  a planted bug. Resume converts the saved step count with the current batch size.
"""
import os

import torch
from torch.nn.functional import cross_entropy

import common
from common import K, N


def main():
    a = common.args()
    if a.world > 1:
        torch.distributed.init_process_group("gloo")
    data = common.Ids()
    order = torch.randperm(N, generator=torch.Generator().manual_seed(0)).tolist() if a.shuffle else list(range(N))
    model = common.model()
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    path = os.path.join(a.ckpt, "ck.pt")
    group = a.bs * a.accum * a.world  # samples per optimizer step
    consumed = step = 0
    if a.phase == "resume":
        ck = torch.load(path, weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = K
        consumed = ck["consumed"] if a.mode == "correct" else K * group
    while consumed < N:
        step += 1
        chunk = order[consumed:consumed + group]
        opt.zero_grad()
        for micro in range(a.accum):
            mine = chunk[micro * a.bs * a.world:(micro + 1) * a.bs * a.world][a.rank::a.world]
            if not mine:
                continue
            batch = [data[i] for i in mine]
            common.log(a.ids, step, a.rank, mine)
            x, y = torch.stack([b["x"] for b in batch]), torch.stack([b["y"] for b in batch])
            (cross_entropy(model(x), y) / a.accum).backward()
        opt.step()
        consumed += len(chunk)
        if step == K and a.phase != "resume":
            if a.rank == 0:
                torch.save({"consumed": consumed, "model": model.state_dict(), "opt": opt.state_dict()}, path)
            if a.world > 1:
                torch.distributed.barrier()
            common.saved(step, a.phase, a.rank)
    common.done(model, a.rank)
    if a.world > 1:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
