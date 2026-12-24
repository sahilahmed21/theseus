"""E10: edge-case resume probes of the Hugging Face Trainer on CPU, predicted
from source reading (transformers 5.27.1):
  - _save_checkpoint writes model -> optimizer -> rng -> trainer_state.json
    straight into checkpoint-N (no temp dir, no rename)       trainer.py:3411-3465
  - get_last_checkpoint picks the highest-numbered *directory* trainer_utils.py:270
  - resume without trainer_state.json leaves global_step = 0   trainer.py:1709-1724
  - data skip = global_step x grad_accum *batches*, not samples trainer.py:1721-1724

T (torn save): crash inside the step-20 save after the model file is written.
               Restart with resume_from_checkpoint=True. Ideal: resume from the last
               *complete* checkpoint (10) and continue the sample order.
B (batch-size change): crash after checkpoint-10 at bs=8; resume at bs=16.
               Ideal (sample-cursor semantics): continue at sample 80 of the epoch order.

Usage: python e10_hf_edge_probe.py <workdir>
"""
import json
import os
import shutil
import subprocess
import sys


def child(mode, out):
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
            if self.training:
                log.write(json.dumps({"ids": idx.tolist()}) + "\n"); log.flush()
            return {"loss": nn.functional.cross_entropy(self.net(x), labels)}

    if mode == "T_crash":
        orig = Trainer._save_optimizer_and_scheduler

        def torn(self, output_dir):
            if self.state.global_step == 20:
                os._exit(137)                 # model already written into checkpoint-20
            return orig(self, output_dir)
        Trainer._save_optimizer_and_scheduler = torn

    class Die(TrainerCallback):
        def on_save(self, a, state, control, **kw):
            if mode == "B_crash" and state.global_step == 10:
                os._exit(137)

    bs = 16 if mode == "B_resume" else 8
    max_steps = {"T_crash": 30, "T_resume": 30, "B_crash": 20, "B_resume": 15, "ref": 64}[mode]
    outdir = os.path.join(out, "ckpt_" + mode[0])
    torch.manual_seed(0)
    args = TrainingArguments(output_dir=outdir, max_steps=max_steps, per_device_train_batch_size=bs,
                             save_steps=10, seed=0, use_cpu=True, report_to="none",
                             dataloader_num_workers=0, learning_rate=1e-2)
    tr = Trainer(model=M(), args=args, train_dataset=DS(), callbacks=[Die()])
    resume = {"T_resume": True, "B_resume": os.path.join(outdir, "checkpoint-10")}.get(mode)
    tr.train(resume_from_checkpoint=resume)
    json.dump({"global_step": tr.state.global_step}, open(os.path.join(out, f"state_{mode}.json"), "w"))


def run(mode, out):
    me = os.path.abspath(__file__)
    r = subprocess.run([sys.executable, me, "--child", mode, out], capture_output=True, text=True,
                       env=dict(os.environ, OMP_NUM_THREADS="1"))
    warn = [l.strip()[:160] for l in r.stderr.splitlines() if "batch" in l.lower()][:3]
    return r.returncode, (r.stderr.strip().splitlines() or [""])[-1][:200], warn


def ids(out, mode):
    p = os.path.join(out, f"log_{mode}.jsonl")
    return [s for l in open(p) for s in json.loads(l)["ids"]] if os.path.exists(p) else []


def main():
    out = sys.argv[1]
    shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
    run("ref", out)
    perm = ids(out, "ref")                       # one full epoch, bs=8: the logical sample order

    rc, _, _ = run("T_crash", out)
    ck = os.path.join(out, "ckpt_T", "checkpoint-20")
    print(f"T: crash exit {rc}; checkpoint-20 files: {sorted(os.listdir(ck)) if os.path.isdir(ck) else 'none'}")
    rc, last, _ = run("T_resume", out)
    got = ids(out, "T_resume")
    st = json.load(open(os.path.join(out, "state_T_resume.json")))["global_step"] if rc == 0 else None
    print(f"T: resume(True) exit {rc}; final global_step {st}; micro-batches run after resume {len(got) // 8}")
    if rc != 0:
        print(f"   error: {last}")
    elif got:
        print(f"   first resumed sample is logical position {perm.index(got[0])} "
              f"(ideal: 80 = continue from last complete checkpoint-10)")
        print(f"   samples trained twice across crash+resume: {len(set(ids(out, 'T_crash')) & set(got))}")

    run("B_crash", out)
    rc, last, warn = run("B_resume", out)
    got = ids(out, "B_resume")
    start = perm.index(got[0]) if got else None
    skipped = len(set(perm[80:start])) if start and start > 80 else 0
    print(f"\nB: resume at bs=16 exit {rc}; first resumed sample at logical position {start} (ideal 80); "
          f"samples silently skipped: {skipped}")
    print(f"   stderr lines mentioning batch: {warn}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3])
    else:
        main()
