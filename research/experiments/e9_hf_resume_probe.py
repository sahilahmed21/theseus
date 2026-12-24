"""E9: is the problem real in a real framework? Resume-equivalence probe of the
Hugging Face Trainer on CPU (free).

Run A: uninterrupted, max_steps=N.
Run B: same config, process hard-exits (os._exit) right after checkpoint-K is
saved; a *new process* resumes from checkpoint-K to N.
Compare per-step logical sample ids (L0), per-step loss, final params (L2).

Model uses dropout (RNG) and a shuffled map-style dataset (sampler RNG).

Usage: python e9_hf_resume_probe.py <workdir> [grad_accum]
"""
import json
import os
import subprocess
import sys

N, K = 20, 10


def child(mode, out, grad_accum):
    import torch
    from torch import nn
    from transformers import Trainer, TrainingArguments, TrainerCallback

    torch.set_num_threads(1)
    log = open(os.path.join(out, f"log_{mode}.jsonl"), "a")

    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return 512

        def __getitem__(self, i):
            g = torch.Generator().manual_seed(i)
            return {"idx": torch.tensor(i), "x": torch.randn(16, generator=g), "labels": torch.tensor(i % 4)}

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 4))

        def forward(self, idx, x, labels):
            loss = nn.functional.cross_entropy(self.net(x), labels)
            if self.training:
                log.write(json.dumps({"ids": idx.tolist(), "loss": loss.item()}) + "\n"); log.flush()
            return {"loss": loss}

    class Die(TrainerCallback):
        def on_save(self, args, state, control, **kw):
            if mode == "crash" and state.global_step == K:
                log.flush(); os._exit(137)   # hard crash: no cleanup

    torch.manual_seed(0)
    args = TrainingArguments(output_dir=os.path.join(out, "ckpt_" + ("A" if mode == "A" else "B")),
                             max_steps=N, per_device_train_batch_size=8, gradient_accumulation_steps=grad_accum,
                             save_steps=K, logging_steps=1, seed=0, use_cpu=True, report_to="none",
                             dataloader_num_workers=0, learning_rate=1e-2)
    tr = Trainer(model=M(), args=args, train_dataset=DS(), callbacks=[Die()])
    tr.train(resume_from_checkpoint=os.path.join(args.output_dir, f"checkpoint-{K}") if mode == "resume" else None)
    torch.save({k: v.clone() for k, v in tr.model.state_dict().items()}, os.path.join(out, f"final_{mode}.pt"))


def main():
    out = sys.argv[1]
    ga = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    os.makedirs(out, exist_ok=True)
    for f in os.listdir(out):
        if f.startswith("log_"):
            os.remove(os.path.join(out, f))
    me = os.path.abspath(__file__)
    env = dict(os.environ, OMP_NUM_THREADS="1")
    for mode in ("A", "crash", "resume"):
        r = subprocess.run([sys.executable, me, "--child", mode, out, str(ga)], env=env, capture_output=True, text=True)
        if mode != "crash" and r.returncode != 0:
            print(r.stderr[-2000:]); sys.exit(1)
        if mode == "crash":
            print(f"crash run exit code: {r.returncode} (137 = simulated hard crash)")

    import torch
    a = [json.loads(l) for l in open(os.path.join(out, "log_A.jsonl"))]
    b = [json.loads(l) for l in open(os.path.join(out, "log_crash.jsonl"))] + \
        [json.loads(l) for l in open(os.path.join(out, "log_resume.jsonl"))]
    print(f"grad_accum={ga}: micro-batches A={len(a)}, crash+resume={len(b)} (crash part {K * ga})")
    ids_a = [x["ids"] for x in a]; ids_b = [x["ids"] for x in b]
    first = next((i for i, (x, y) in enumerate(zip(ids_a, ids_b)) if x != y), None)
    print(f"L0 sample ids identical: {ids_a == ids_b}; first differing micro-batch: {first}")
    sa, sb = [s for x in ids_a for s in x], [s for x in ids_b for s in x]
    print(f"   samples seen: A={len(sa)} unique={len(set(sa))} | B={len(sb)} unique={len(set(sb))} | "
          f"set equal: {set(sa) == set(sb)}")
    la, lb = [x["loss"] for x in a], [x["loss"] for x in b]
    firstl = next((i for i, (x, y) in enumerate(zip(la, lb)) if x != y), None)
    print(f"loss identical per micro-batch: {la == lb}; first differing: {firstl}")
    fa, fb = torch.load(os.path.join(out, "final_A.pt")), torch.load(os.path.join(out, "final_resume.pt"))
    same = all(torch.equal(fa[k], fb[k]) for k in fa)
    md = max((fa[k] - fb[k]).abs().max().item() for k in fa)
    print(f"L2 final params bitwise equal: {same}; max abs diff {md:.3e}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        main()
