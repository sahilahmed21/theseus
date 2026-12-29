"""What every adapter shares: arguments, the dataset, the model and the log lines the parent reads."""
import argparse
import hashlib
import json
import os
import time

import torch

N, K = 192, 6  # samples, and the optimizer step after which the checkpoint is taken


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--ids", required=True)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--shuffle", type=int, default=0)
    p.add_argument("--phase", choices=("ref", "victim", "resume"), required=True)
    p.add_argument("--mode", default="default")
    a = p.parse_args()
    a.rank, a.world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    torch.set_num_threads(1)
    return a


class Ids(torch.utils.data.Dataset):
    """Sample i carries its own id, so the training step can report what it consumed."""

    def __len__(self):
        return N

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(1000 + i)
        return {"id": torch.tensor(i), "x": torch.randn(16, generator=g), "y": torch.tensor(i % 4)}


def model():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.ReLU(), torch.nn.Linear(32, 4))


def log(prefix, step, rank, ids):
    """Call where the batch is trained, not where it is loaded."""
    with open("%s.r%d.jsonl" % (prefix, rank), "a") as f:
        f.write(json.dumps({"step": step, "rank": rank, "ids": [int(i) for i in ids]}) + "\n")


def saved(step, phase, rank=0):
    """The checkpoint of `step` is on disk. The victim now waits to be killed."""
    if rank == 0:
        print("CKPT %d" % step, flush=True)
    if phase == "victim":
        time.sleep(600)


def state_hash(module):
    h = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        value = value.full_tensor() if hasattr(value, "full_tensor") else value  # torchtitan DTensor
        h.update(name.encode() + repr(value.tolist()).encode())  # exact for floats, no NumPy needed
    return h.hexdigest()


def done(module, rank=0):
    if rank == 0:
        print("STATE %s" % state_hash(module), flush=True)
