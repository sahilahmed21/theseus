# Crash and resume checks against HF Trainer, torchtitan and TorchFT (CPU)

Optional study from `design/PLAN.md` M6 and `research/THESEUS_RESEARCH.md` 14.5 to 14.6. Run 2026-12-28 to 29 on one machine (Intel Core Ultra 7 255U, 14 threads, Ubuntu 24.04.5, Python 3.12.3). Other jobs were loading the machine for much of the run.

**[Verified]** means a count from a run of the harness here. **[Inference]** means a reading of the code or a judgement that no run isolates.

## Summary

| Finding | Counts | Silent | Status |
|---|---|---|---|
| TorchFT: step 1 applies half the gradient when two replicas init-sync with the default async quorum | 30/30, controls 0/90 | yes | no matching upstream issue found |
| torchtitan: resume with a changed tokens-per-microbatch skips or repeats packed data | 4/4 changed, control 0/2 | yes (exit 0) | no matching upstream issue found |
| HF Trainer: kill while re-saving an existing `checkpoint-N` loads new weights with old optimizer state | 30/100 kills | yes | already filed: transformers#50677 |
| HF Trainer: resume with changed world size or grad accumulation skips or repeats samples | 2/2 per case | yes | batch-size variant was E10; upstream status of these two not searched |
| HF Trainer: resume ignores a changed `learning_rate` | 2/2 | yes | [Inference] standard PyTorch behaviour: optimizer state restores `param_groups` |
| HF Trainer: missing `optimizer.pt`, `scheduler.pt` or `rng_state.pth` is skipped | 12/12 | yes | [Inference] deliberate in code (`os.path.isfile` guards); documentation not checked |
| HF Trainer: kill during a first save blocks auto-resume | 96/100 kills | no | E10 class |
| torchtitan: kill while rewriting a step after rollback leaves a step that fails to load | 18/40 kills | no | [Inference] old `.metadata` marks a half-rewritten step as complete |

Bitwise resume right after a complete save held everywhere: HF 10/10, torchtitan 10/10, TorchFT restarts as below.

[Inference] Against the research go/no-go gate (at least 3 new correctness bugs, one silent): this study supports **two** candidates that a search did not find filed (TorchFT, torchtitan). HF world size and grad accumulation might count as a third, but I did not search for them. "Not found in a search" is not proof of novelty. Nothing was filed.

## Second run (2026-12-29)

A second run reproduced the two silent findings that had no existing upstream report we could find:

- TorchFT, `init_sync` with async quorum: step 1 diverged in 30 of 30 trials; the other three configurations matched in 90 of 90.
- torchtitan, packed data: changing 64 tokens per microbatch to 128 skipped 64 tokens, and to 32 repeated 32; the unchanged control was exact.

Nothing has been filed upstream. The stated causes are inference.

## Versions

torch 2.16.0+cpu, transformers 5.27.1, accelerate 1.16.0, torchtitan 0.5.0, torchft 0.3.1, datasets 5.2.0, grain 0.2.18. All from PyPI, torch from the PyTorch CPU index. Full freeze: `compare_requirements.txt`.

`torchft` 0.3.1 does not import with `opentelemetry-sdk` 1.46.2, which pip resolves by default (`ImportError: cannot import name 'LoggingHandler'`). I pinned `opentelemetry-{api,sdk,exporter-otlp-proto-http}==1.39.1`. [Verified]

## Commands

```sh
uv venv --python 3.12 target/compare-venv
P=target/compare-venv/bin/python
uv pip install -p $P torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install -p $P transformers==5.27.1 accelerate==1.16.0 torchtitan==0.5.0 torchft==0.3.1
uv pip install -p $P opentelemetry-sdk==1.39.1 opentelemetry-api==1.39.1 opentelemetry-exporter-otlp-proto-http==1.39.1

$P research/experiments/compare_hf.py      target/compare-runs/hf 100
$P research/experiments/compare_titan.py   target/compare-runs/titan 40
$P research/experiments/compare_titan.py   target/compare-runs/titan_packed packed
$P research/experiments/compare_torchft.py target/compare-runs/ft 100                # all blocks, over 2 h here
$P research/experiments/compare_torchft.py target/compare-runs/ft_start 100 startup
```

Raw output is in `research/results/compare_*`, with local paths rewritten to `.`. The TorchFT run was cut off by a 2 h limit, so its blocks are split across `compare_torchft_run1.txt` (counts only), `compare_torchft_run2.json` and `compare_torchft_run3.json`. The scripts changed between those runs only in what they log and in the added `startup` block.

## Method

- One harness script per framework. Fixed seed, one thread per process.
- "exact" means the resumed run's per-step sample ids, loss and final parameter hash equal the uninterrupted run's. "loud" means a non-zero exit or an error. "silent" means exit 0 with a different result.
- Kill trials send SIGKILL to the process group at a uniformly random time inside a window after a save starts. This samples crash points. It does not enumerate them.
- HF and torchtitan train 30 steps and checkpoint every 10, so the killed or damaged `checkpoint-20` is mid-run. A first pass with 20 steps hid mixed optimizer state, because nothing trained after the resume.

## HF Trainer

| Check | Result [Verified] |
|---|---|
| (a) hard exit after a complete save, resume in a new process | 10/10 exact |
| (b) kill during a first save (100 trials, 98 before the save returned) | 96 loud (62 `FileNotFoundError`, 34 `ValueError`), 4 exact, 0 silent. No fallback to the older checkpoint |
| (b) kill while a second run rewrites an existing `checkpoint-20` (100 trials, all before the save returned) | 45 old checkpoint loaded intact, 25 loud, **30 silent** |

File hashes of the 30 silent cases: 29 held run B's `model.safetensors` with run A's `optimizer.pt` and `scheduler.pt`; 1 held B's model and optimizer with A's scheduler.

(c) Resume from `checkpoint-10`, 80 samples consumed (160 with world size 2), 2 repetitions each:

| Change | Outcome [Verified] | Warning |
|---|---|---|
| batch 8 to 16 | skips 80 samples | args mismatch with `trainer_state.json` |
| batch 8 to 4 | repeats 40 | same |
| grad accumulation 1 to 2 | skips 80 | none |
| world size 1 to 2 | skips 80 | none about data |
| world size 2 to 1 | repeats 80 | none |
| dataloader workers 0 to 2 | exact | none |
| learning rate 1e-2 to 5e-2 | result identical to lr 1e-2: the new value is ignored | none |

(d) Truncate or delete one file, 2 repetitions, on `checkpoint-20` and on `checkpoint-10`, each as the newest (48 runs): 28 loud, 12 silent, 8 exact.

- Loud: any damage to `model.safetensors` or `trainer_state.json`; truncation of `optimizer.pt`, `scheduler.pt`, `rng_state.pth`.
- Silent: deletion of `optimizer.pt`, `scheduler.pt` or `rng_state.pth`. No warning.
- Exact: `training_args.bin`, which resume does not read.

[Inference] A crash cannot produce the deletion cases on a first save, because `trainer_state.json` is written last. They model damage from outside the trainer.

## torchtitan

**It does not run on CPU unmodified**: `AttributeError: module 'torch._C' has no attribute '_cuda_setDevice'` [Verified]. The harness applies two shims in the child process:

1. `device_type` and `device_module` replaced by a `torch.cpu` stand-in.
2. `FlexAttention` replaced by causal `scaled_dot_product_attention`, because FlexAttention has no CPU backward.

The checkpointer, data loader, trainer loop and resume path are unmodified. [Inference] The findings do not depend on the shims, but no GPU run confirms that. Model: llama3 `debugmodel` cut to 2 layers. Default sync checkpointing. `last_save_model_only=False` except in the extend case. The default seed is random, so the harness sets `debug.seed` and `deterministic`.

| Check | Result [Verified] |
|---|---|
| (a) hard exit after a complete save | 10/10 exact |
| (b) kill during a first save (40 trials, 25 before the save returned) | 40/40 exact (falls back to the last complete step, or starts fresh) |
| (b) kill while a rollback to step 10 rewrites `step-20` (40 trials) | 21 new step loaded, 18 loud (`CheckpointException`, no fallback to `step-10`), 1 old step intact, 0 silent |

One trial was first scored silent by the harness. Its `step-20` files were byte-identical to run A's, so the kill landed before any write. The row is marked in `compare_titan.json`, and the script now checks hashes.

(c) Resume from `step-10`, 2 repetitions each:

| Change | Outcome [Verified] |
|---|---|
| tokens per microbatch 64 to 128, packed data | **skips 64 tokens**, exit 0 |
| tokens per microbatch 64 to 32, packed data | **repeats 32 tokens**, exit 0 |
| tokens 64 to 64, packed (control) | contiguous |
| tokens 64 to 128 or 32, unpacked data | exact. This test is vacuous: one document per step at any size |
| grad accumulation 1 to 2 | cursor continues, nothing skipped |
| `num_prefetch_microbatches` 2 to 8 | exact |
| learning rate 1e-3 to 5e-2 | the result changes, so the new value is applied |
| world size 1 to 2 | loud (`CheckpointException`) |
| world size 2 to 1 | loud: `cannot resume after changing the effective data-parallel degree` |
| extend a finished run (default model-only final save) | final export goes to `exports/`; resume restarts from `step-20` and redoes the last steps |

The packed offsets were measured on raw input tokens. In both directions the offset equals new size minus old size, one microbatch. [Inference] The restored loader position is off by the one microbatch in flight; I did not isolate the cause in the code. The harness did not save warnings for this block.

(d) 16 runs. Loud: truncated `.metadata`, truncated or deleted `__0_0.distcp`. Deleted `.metadata`: the step is treated as incomplete and the previous one loads, exact (with no previous step, a fresh start).

## TorchFT

TorchFT keeps no checkpoint on disk. A joining replica receives model and optimizer state from a peer over HTTP, so the save-time checks target that transfer. Lighthouse bound to localhost. Two replica groups of one rank each, both computing the same batch at each step, so `(g+g)/2 == g` bit for bit and every committed weight hash must equal the single-replica run's. Three replicas would not be bit-exact. The test has no data position or RNG, because TorchFT holds neither.

### The step-1 finding

Two replicas start together, no kill, lighthouse `--min_replicas 2` so both are in the first quorum [Verified]:

| `use_async_quorum` | `init_sync` | Wrong weights |
|---|---|---|
| True (default) | True (default) | **30/30** |
| True | False | 0/30 |
| False | True | 0/30 |
| False | False | 0/30 |

All 30 have the same step-1 hash. It equals one SGD step with the gradient scaled by 0.5, computed separately. Both replicas agree with each other, `num_participants()` reports 2, and nothing errors. With `min_replicas=1` the same hash appeared when both happened to join the first quorum.

[Inference] Cause, from `manager.py`: `allreduce` zeroes the gradient of a healing replica (`if not self.is_participating(): tensor.zero_()`) and divides by `num_participants()`, which in async mode is `max_world_size` and includes that replica. The `num_participants` docstring says "the number of replicas participating in the current step". With n replicas the factor would likely be 1/n; that was not tested.

### Kill during transfer

`r1` is killed and restarted, then the receiver or the sender is killed at a random point after the transfer starts.

| Scenario | async quorum True | async quorum False |
|---|---|---|
| plain restart | 20/20 exact | 20/20 exact |
| kill receiver, run 1 (34 and 77 of 100 mid-transfer) | 89 exact, 11 wrong | 100/100 exact |
| kill sender, run 1 for True (16 mid), run 2 for False (70 mid) | 91 exact, 9 wrong | 100/100 exact |
| kill receiver, run 3 (4 mid) | 94 exact, 6 wrong | |
| kill sender, run 3 (5 mid) | 96 exact, 4 wrong | |

All 10 wrong cases in run 3, and all 5 in a separate 80-trial diagnosis run (`compare_torchft_diag.txt`), diverge at step 1 with the startup hash, before any kill. So they are the step-1 finding, not a crash-handling fault. The per-trial rows of run 1 were lost to the time limit, so the cause of its 20 is [Inference]. No kill produced a wrong commit with async quorum False.

With async True a wrong start keeps every later hash wrong, so those 15 trials say nothing about recovery.

### Torn transfer

The sender writes half of the state. 5 repetitions per row, same result in both quorum modes (10 per row) [Verified]:

| Fault | Result |
|---|---|
| once | receiver errors (`ValueError`), retries, joins. 10/10, 0 wrong commits |
| every time | receiver errors on each retry (7 in the window). **The healthy replica commits nothing for 60 s**, 10/10. 0 wrong commits |

[Inference] The stall follows from the failed joiner staying in the quorum, so each step's gloo allreduce times out (10 s here). It is loud in the logs. Whether TorchFT should evict such a joiner is a design question; `max_retries` was not set.

## Not run

- torchtitan without the CPU shims, FSDP, pipeline or tensor parallel, async checkpoint modes, HF export.
- TorchFT replica groups with more than one rank (the area of torchft#415 and #421), PG checkpoint transport, DiLoCo and local SGD, NCCL.
- Accelerate on its own, DeepSpeed, OLMo-core (the research gate listed it; this task did not).
- Power loss, bit flips, network filesystems, remote storage, GPUs, more than one machine.

One observation from source, not tested: TorchFT's `HTTPTransport` server listens on all interfaces without authentication, and the receiver loads the response with `torch.load(weights_only=False)`.

## What these frameworks do that Theseus does not

This study asks a narrow question that Theseus was built to answer. It is not a ranking.

- All three train on GPUs, with CUDA kernels, mixed precision and compiled models. Theseus is CPU only.
- They run at real scale over many machines. torchtitan has FSDP, tensor, pipeline, context and expert parallelism; HF has DDP, FSDP and DeepSpeed through Accelerate. Theseus has none of these.
- TorchFT recovers a replica from a live peer without restarting the job, with peer-to-peer state transfer and several synchronization strategies. Theseus recovers from a shared on-disk store.
- They support arbitrary models, optimizers, data formats, tokenizers and hubs. Theseus has a fixed small op set.
- They do this at production speed. Theseus pays for bit-exactness (`design/cost_of_exactness.html`).

Theseus was not rerun here. Its own crash results come from its own tests and are not a like-for-like comparison with these.
