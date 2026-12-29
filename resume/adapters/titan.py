"""torchtitan's Trainer with its GrainDataLoader and DCP checkpoints, one epoch (repeat=False).

The ids are word tokens: document i holds 8 words no other document has. A "batch" of the harness
is bs * 8 tokens per microbatch. mode packed adds ConcatThenSplitPackingConfig.

torchtitan assumes CUDA. Two stand-ins run it on CPU, both outside checkpoint, loader and resume code:
a torch.cpu device module, and causal scaled_dot_product_attention instead of FlexAttention.
"""
import dataclasses
import json
import os
import socket
import types

if "RANK" not in os.environ:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = str(s.getsockname()[1])
    os.environ.update(RANK="0", LOCAL_RANK="0", WORLD_SIZE="1", MASTER_ADDR="127.0.0.1", MASTER_PORT=port)
os.environ["WANDB_MODE"] = "disabled"

import torch
import torch.nn.functional as F
import torchtitan.tools.utils as titan_utils

import common
from common import K

DOCS, WORDS = 192, 8


def shim_device():
    cpu = types.ModuleType("cpu_shim")
    cpu.__dict__.update({k: getattr(torch.cpu, k) for k in dir(torch.cpu) if not k.startswith("__")})
    cpu.current_device = lambda: 0
    cpu.get_device_name = lambda *a: "cpu"
    cpu.get_device_properties = lambda *a: types.SimpleNamespace(total_memory=2**34, name="cpu")
    cpu.reset_peak_memory_stats = cpu.empty_cache = cpu.synchronize = lambda *a: None
    cpu.memory_stats = lambda *a: {}
    cpu.memory = types.SimpleNamespace(_record_memory_history=lambda *a, **k: None)
    cpu.is_initialized = lambda: True
    titan_utils.device_type, titan_utils.device_module = "cpu", cpu


def shim_attention():
    from torchtitan.models.common.attention import attention

    def flex(q, k, v, *, scale=None, enable_gqa=False, **kw):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale, enable_gqa=enable_gqa), None

    attention.FlexInnerAttention.compiled_flex_attn = staticmethod(flex)


def main():
    a = common.args()
    shim_device()
    from tokenizers import Tokenizer, models, pre_tokenizers
    from torchtitan.components.checkpointer.dcp import CheckpointManager
    from torchtitan.components.data.dataset import SingleDatasetConfig
    from torchtitan.components.data.loader import GrainDataLoader
    from torchtitan.components.data.packing import ConcatThenSplitPackingConfig
    from torchtitan.components.data.sources import IndexedJsonlSource
    from torchtitan.components.data.text_datasets import TextProcessor
    from torchtitan.components.loss import CrossEntropyLoss
    from torchtitan.components.optim import Optim
    from torchtitan.components.optim.optimizer import AdamW, OptimizersContainer
    from torchtitan.config.configs import DebugConfig, TrainingConfig
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.models.llama3 import flavors
    from torchtitan.trainer import Trainer

    shim_attention()

    assets = os.path.abspath(a.ids + ".assets")
    os.makedirs(assets, exist_ok=True)
    vocab = {"<bos>": 0, "<eos>": 1, "<unk>": 2, **{"w%d" % i: i for i in range(3, 2048)}}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.save(os.path.join(assets, "tokenizer.json"))
    with open(os.path.join(assets, "tokenizer_config.json"), "w") as f:
        json.dump({"bos_token": "<bos>", "eos_token": "<eos>"}, f)
    data = os.path.join(assets, "data.jsonl")
    with open(data, "w") as f:
        for i in range(DOCS):
            f.write(json.dumps({"text": " ".join("w%d" % (i * WORDS + j + 3) for j in range(WORDS))}) + "\n")

    dataset = SingleDatasetConfig(source=IndexedJsonlSource.Config(patterns=(data,)), processor=TextProcessor.Config())
    if a.mode == "packed":
        dataset = ConcatThenSplitPackingConfig(dataset=dataset)
    parallelism = ParallelismConfig(data_parallel_replicate_degree=a.world, data_parallel_shard_degree=1)
    model = flavors._debugmodel("flex", seq_len=32, parallelism=parallelism)
    model = dataclasses.replace(model, layers=model.layers[:2])
    tokens = a.bs * WORDS
    trainer = Trainer(Trainer.Config(
        model=model,
        parallelism=parallelism,
        optim=Optim.Config(optimizer=OptimizersContainer.Config(
            optimizers=[AdamW.Config(pattern=".*", lr=1e-3)]), max_norm=1.0),
        loss=CrossEntropyLoss.Config(),
        debug=DebugConfig(seed=0, deterministic=True),
        hf_assets_path=assets,
        dump_folder=os.path.abspath(a.ids + ".dump"),
        training=TrainingConfig(num_tokens_per_microbatch_per_dp_rank=tokens,
                                num_tokens_per_train_step=tokens * a.world * a.accum, steps=10_000),
        dataloader=GrainDataLoader.Config(dataset=dataset, shuffle=bool(a.shuffle), seed=0, repeat=False),
        checkpointer=CheckpointManager.Config(folder=a.ckpt, interval=K, load_step=-1,
                                              last_save_model_only=False),
    ))
    engine = trainer.engine
    pending = []
    generate = trainer.microbatch_generator

    def watched(loader):
        for microbatch in generate(loader):
            pending.extend(t - 3 for t in microbatch.as_input_dict()["input"].flatten().tolist() if t > 2)
            yield microbatch

    trainer.microbatch_generator = watched
    forward_backward = engine.forward_backward

    def trained(*args, **kwargs):
        result = forward_backward(*args, **kwargs)
        common.log(a.ids, engine.num_completed_steps + 1, a.rank, pending)
        pending.clear()
        return result

    engine.forward_backward = trained
    checkpointer = engine.checkpointer
    save = checkpointer.save

    def held(step, last_step=False):
        due = checkpointer._should_save(step, last_step)
        result = save(step, last_step=last_step)
        if due and step == K and a.phase != "resume":
            common.saved(K, a.phase, a.rank)
        return result

    checkpointer.save = held
    trainer.train()
    state = torch.nn.ModuleDict({"m%d" % i: part for i, part in enumerate(engine.model_parts)})
    common.done(state, a.rank)
    trainer.close()


if __name__ == "__main__":
    main()
