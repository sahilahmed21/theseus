"""torchdata StatefulDistributedSampler: loading state at a new world size skips or repeats samples, silently.

The state is a per-process count with no process count. One process plays every rank in turn.

    pip install torch torchdata==0.11.0
    python torchdata_world_size.py
"""
from collections import Counter

from torchdata.stateful_dataloader import StatefulDataLoader
from torchdata.stateful_dataloader.sampler import StatefulDistributedSampler

N, BATCH, STEPS = 192, 8, 6


def loader(world, rank):
    data = list(range(N))
    sampler = StatefulDistributedSampler(data, num_replicas=world, rank=rank, shuffle=False)
    return StatefulDataLoader(data, batch_size=BATCH, sampler=sampler)


for old_world, new_world in ((2, 2), (2, 1), (1, 2)):
    seen, state = Counter(), None
    for rank in range(old_world):
        running = loader(old_world, rank)
        for step, batch in enumerate(running, 1):
            seen.update(batch.tolist())
            if step == STEPS:
                state = running.state_dict()  # the same count on every rank
                break
    for rank in range(new_world):
        resumed = loader(new_world, rank)
        resumed.load_state_dict(state)
        for batch in resumed:
            seen.update(batch.tolist())
    print("world size %d -> %d  never trained: %-3d trained twice: %d" % (
        old_world, new_world, N - len(seen), sum(c - 1 for c in seen.values())))
