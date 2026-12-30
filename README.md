<img src="assets/icon.svg" width="64" height="64" alt="">

# Theseus

[![ci](https://github.com/sahilahmed21/theseus/actions/workflows/ci.yml/badge.svg)](https://github.com/sahilahmed21/theseus/actions/workflows/ci.yml)

## Does your training run survive a resume?

I stopped a training run partway, changed one setting, resumed it, and counted the samples that were never
trained or trained twice. Measured on CPU, one epoch of 192 samples, unshuffled:

| Tool | Batch size doubled | Batch size halved | 2 processes to 1 |
| --- | --- | --- | --- |
| Accelerate 1.16.0, either resume path | loses 48 | repeats 24 | repeats 48 |
| Lightning 2.6.6 with `StatefulDataLoader` | loses 48 | correct | loses 24, repeats 72 |
| HF Trainer 5.27.1 | loses 48, warns | repeats 24, warns | repeats 48 |
| torchdata 0.11.0 `StatefulDataLoader` | correct | correct | repeats 48 |
| torchtitan 0.5.0, packed data (of 1536 word tokens) | loses 57 | repeats 29 | not measured |
| Theseus (the runtime in this repo) | refuses | refuses | correct |

Where a cell does not say "warns", nothing was printed about it. Unchanged resumes are exact for these rows.

Shuffled data, accumulation, loader workers, development versions and the reason behind each row are in
**[resume/RESULTS.md](resume/RESULTS.md)**. Reproduce it:

```sh
resume/setup.sh              # hash-pinned environments, needs uv and Rust
python3 resume/check.py      # every tool, every setting
```

How it decides: each training step logs the sample ids it consumed, the process is killed with SIGKILL after a
checkpoint, and a judge that imports no training library counts the ids. A loop with a planted resume bug must be
caught with the exact count, or CI fails. Design: [design/RESUME_CHECK.md](design/RESUME_CHECK.md). Single-file
reproductions: [resume/repro](resume/repro).

## The runtime behind it: it refuses instead of guessing

A CPU training runtime where you can `kill -9` any process at any moment, change the number of workers, switch SIMD kernels mid-run, and still finish with the **same bytes** as an uninterrupted run.

One SHA-256 checks it: every step writes a commit record that chains to the previous one, so the hash of the last record covers the whole history.

## Why

Training that resumes after a failure can run on silently different state: a stale cursor, a half-written checkpoint, a worker that joined late. Floating point noise hides these bugs, because "the numbers differ a little" looks normal. Theseus removes the noise by construction, so any difference is a bug.

## Runtime results

| Check | Result |
|---|---|
| Tiny GPT demo (workers 4 to 2 to 8, kernel switch, random `kill -9`) | 1,000 of 1,000 runs identical to golden; 95% upper bound on failure rate 0.003 |
| Signals delivered during that campaign | 6,132 kills, 20.8% of coordinator kills inside a commit |
| Enumerated crash points | MLP: 454 coordinator and init plus 172 worker. GPT: 255. All recover to golden |
| Power loss (simulated crash states from a POSIX model) | 0 violations; the tool found a real missing directory `fsync` during development |
| Negative controls | Injected bugs are detected (in-place commit, bad reduction order, wrong mean, split-K GEMM, libm `exp`, and more) |
| Matrix multiply versus OpenBLAS, 1 thread | 0.94x |
| Commit cost per GPT step | about 11% of step time at `--snapshot-every 1`, about 4% at 8 (noisy laptop disk) |

Method and limits: [design/TESTING.md](design/TESTING.md), [design/THESIS.md](design/THESIS.md), [design/cost_of_exactness.html](design/cost_of_exactness.html).

## How it works

```
              run directory (the only shared state)
  genesis.json   objects/<sha>   commits/<t>.json   scratch/<commit>/<shard>.grad
       ^              ^                ^                        ^
       |              |   publish      |                        | publish gradient
  +----+--------------+----------------+----+          +--------+---------+
  | coordinator (1 process, holds a lock)   |  tasks   | workers          |
  | plan, reduce, clip, AdamW, commit       |<-------->| (stateless)      |
  +--------------------+--------------------+  (hints) +------------------+
                       | links against
  +--------------------v----------------------------------------+
  | theseus-bits: every operation that decides a bit            |
  | no file I/O, clocks, libm or hash maps (enforced by lint)   |
  +-------------------------------------------------------------+
```

1. **Logical, not physical.** Data order, logical shards, the reduction tree and arithmetic order depend only on the run identity and the step. Worker count, threads and kernel cannot reach a bit.
2. **Publish once.** No file changes after its name exists. A step becomes real at one syscall, `link(2)` of its commit record, which lets exactly one writer win.
3. **Addresses are fences.** A gradient is stored under the hash of the commit it was computed from, so stale work cannot be named by a current reader.
4. **Messages are hints.** Losing or duplicating them costs time, never correctness.

## Quick start

Needs Linux on x86-64 with AVX2 and FMA, Rust 1.99.1, and Python 3 with NumPy.

```sh
cargo build --release
T=target/release/theseus
$T gen-data /tmp/data.bin --records 4000 --seed 7
$T init /tmp/run --config tools/slice.json --data /tmp/data.bin
$T run  /tmp/run --config tools/slice.json --data /tmp/data.bin --workers 4
$T status /tmp/run
python3 tools/check.py /tmp/run     # independent verifier, shares no code with the runtime
```

Kill any process while it runs, start it again, and the final hash does not change.

Useful options: `--kernel scalar|avx2`, `--threads n`, `--snapshot-every k`, `--dual-exec`, and `theseus repair` for a damaged state file.

```sh
tools/ci.sh                    # about 2 minutes: build, lints, tests, golden heads, smoke checks
tools/ci.sh full               # adds the slow crash, fault and power-loss suites
python3 tools/chaos.py demo    # the failure demo on the small network
```

## Compared with existing frameworks

The same kind of crash and resume checks, run on CPU against HF Trainer, torchtitan and TorchFT, are in [research/results/comparison.md](research/results/comparison.md). HF Trainer and torchtitan resumed bit for bit after a clean save. Torn saves, configuration changes on resume and one startup race produced silent divergences. These are reproductions with stated limits, the causes given are inference, and nothing has been filed upstream.

## What it does not promise

- CPU only, x86-64 with AVX2 and FMA, one host. No GPU, ARM or multi-node claim.
- Power loss is checked against a POSIX crash model, not on real hardware.
- Value faults (bit flips, a bug in one kernel) are detected, and only contained with `--dual-exec`, which roughly doubles step time.
- Not a production trainer: the models are a small MLP and a 1M-parameter GPT.

The full list is in [design/SPEC.md](design/SPEC.md), section 8.

## Documentation

| File | Contents |
|---|---|
| [THESIS](design/THESIS.md) | The claim, what is new, hypotheses and results |
| [SPEC](design/SPEC.md) | Guarantees G1 to G9 and the exact numeric and storage formats |
| [ARCHITECTURE](design/ARCHITECTURE.md) | Components, protocol, recovery, design decisions, adversarial review |
| [FAILURE_MODEL](design/FAILURE_MODEL.md) | Fault classes and every failure's recovery |
| [TESTING](design/TESTING.md) | Oracles, fault injection, negative controls |
| [WHY](design/WHY.md) | Why each choice was made and what was rejected |
| [research/](research/) | Background research and experiments |

## License

Apache-2.0. See [LICENSE](LICENSE).
