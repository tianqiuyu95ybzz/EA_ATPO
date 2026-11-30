"""Bounded original VeRL SFT smoke at the pinned ATPO checkout."""
import argparse
import json
import os
from pathlib import Path
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class RenderedTokenizer:
    """Official records already contain the assistant header and end token."""
    eos_token = ""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __getattr__(self, attr):
        return getattr(self.tokenizer, attr)

    def apply_chat_template(self, messages, *, add_generation_prompt, tokenize, **kwargs):
        if len(messages) != 1 or messages[0]["role"] != "user" or tokenize or not add_generation_prompt:
            raise ValueError("unexpected preformatted SFT call")
        return messages[0]["content"]

    def __call__(self, *args, **kwargs):
        return self.tokenizer(*args, **kwargs)


def prepare(source, model, directory):
    import pandas as pd
    import pyarrow
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    chosen = []
    with source.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            prompt, response = row["prompt"], row["response"]
            if not prompt.rstrip().endswith("<|im_start|>assistant") or not response.rstrip().endswith("<|im_end|>"):
                raise ValueError("published record has unexpected format")
            if len(tokenizer(prompt, add_special_tokens=False).input_ids) + len(
                    tokenizer(response, add_special_tokens=False).input_ids) <= 1024:
                chosen.append(row)
                if len(chosen) == 4:
                    break
    if len(chosen) != 4:
        raise ValueError("no smoke cohort")
    for filename, records in (("smoke_train.parquet", chosen[:2]), ("smoke_val.parquet", chosen[2:])):
        path = directory / filename
        if path.exists():
            raise FileExistsError(path)
        pd.DataFrame(records).to_parquet(path, index=False)
    # Fail before allocating a model if the upstream dataset would alter published boundaries.
    from omegaconf import OmegaConf
    from verl.utils.dataset.sft_dataset import SFTDataset
    dataset = SFTDataset(str(directory / "smoke_train.parquet"), RenderedTokenizer(tokenizer),
                         OmegaConf.create({"prompt_key": "prompt", "response_key": "response", "max_length": 1024}))
    for i, row in enumerate(chosen[:2]):
        got = dataset[i]
        expected = tokenizer(row["prompt"], add_special_tokens=False).input_ids
        expected += tokenizer(row["response"], add_special_tokens=False).input_ids
        assert got["input_ids"][:len(expected)].tolist() == expected
        assert int(got["loss_mask"].sum()) > 0
    print("ATPO_DATASET_PASS original_prompt_response_boundaries=2", flush=True)


def smoke(model, directory, checkpoint, upstream):
    import torch.distributed.fsdp as fsdp
    from omegaconf import OmegaConf
    from verl.trainer import fsdp_sft_trainer as trainer
    actual = Path(trainer.__file__).resolve()
    if actual != upstream / "codes/verl/trainer/fsdp_sft_trainer.py":
        raise ValueError("wrong trainer module: " + str(actual))
    if int(os.environ.get("WORLD_SIZE", "0")) != 2:
        raise ValueError("bounded smoke requires two ranks")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    free, total = torch.cuda.mem_get_info(rank)
    if free < 40 * 2**30:
        raise RuntimeError("shared memory headroom insufficient")
    torch.cuda.set_per_process_memory_fraction(28 * 2**30 / total, rank)
    torch.backends.cuda.enable_flash_sdp(False)
    from_pretrained = AutoModelForCausalLM.from_pretrained
    def load_with_sdpa(*args, **kwargs):
        if kwargs.get("attn_implementation") != "flash_attention_2":
            raise ValueError("upstream attention call changed")
        kwargs["attn_implementation"] = "sdpa"
        return from_pretrained(*args, **kwargs)
    original_dataset = trainer.create_sft_dataset
    def raw_dataset(paths, data, tokenizer):
        return original_dataset(paths, data, RenderedTokenizer(tokenizer))

    original_clip = fsdp.FullyShardedDataParallel.clip_grad_norm_
    def track_norm(self, *args, **kwargs):
        norm = original_clip(self, *args, **kwargs)
        if not torch.isfinite(norm).item() or norm.item() <= 0:
            raise RuntimeError("invalid smoke gradient norm")
        print(f"ATPO_GRAD_PASS rank={rank} norm={norm.item()}", flush=True)
        return norm

    original_step = torch.optim.AdamW.step
    def track_step(self, *args, **kwargs):
        result = original_step(self, *args, **kwargs)
        print(f"ATPO_OPTIMIZER_STEP rank={rank}", flush=True)
        return result

    AutoModelForCausalLM.from_pretrained = staticmethod(load_with_sdpa)
    trainer.create_sft_dataset = raw_dataset
    fsdp.FullyShardedDataParallel.clip_grad_norm_ = track_norm
    torch.optim.AdamW.step = track_step
    cfg = OmegaConf.load(upstream / "codes/verl/trainer/config/sft_trainer.yaml")
    cfg.data.train_files = str(directory / "smoke_train.parquet")
    cfg.data.val_files = str(directory / "smoke_val.parquet")
    cfg.data.prompt_key = "prompt"
    cfg.data.response_key = "response"
    cfg.data.train_batch_size = 2
    cfg.data.micro_batch_size_per_gpu = 1
    cfg.data.max_length = 1024
    cfg.model.partial_pretrain = str(model)
    cfg.model.fsdp_config.model_dtype = "bf16"
    cfg.model.strategy = "fsdp"
    cfg.model.fsdp_config.cpu_offload = True
    cfg.model.fsdp_config.offload_params = True
    cfg.trainer.default_local_dir = str(checkpoint)
    cfg.trainer.project_name = "atpo-original-reproduction"
    cfg.trainer.experiment_name = "two-rank-smoke"
    cfg.trainer.total_epochs = 1
    cfg.trainer.total_training_steps = 1
    cfg.trainer.logger = ["console"]
    cfg.trainer.save_freq = 1
    cfg.trainer.test_freq = 1
    cfg.trainer.n_gpus_per_node = 2
    cfg.trainer.resume_mode = "disable"
    cfg.trainer.checkpoint.save_contents = ["model", "optimizer", "extra", "hf_model"]
    if rank == 0:
        OmegaConf.save(cfg, directory / "sft_smoke_resolved.yaml", resolve=True)
    trainer.run_sft(cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["prepare", "smoke"])
    for name in ("upstream", "model", "data", "checkpoint"):
        parser.add_argument("--" + name, required=True, type=lambda value: Path(value).resolve())
    options = parser.parse_args()
    os.umask(0o077)
    sys.path.insert(0, str(options.upstream / "codes"))
    if options.phase == "prepare":
        prepare(options.upstream / "dataset/sft_training_data.jsonl", options.model, options.data)
    else:
        smoke(options.model, options.data, options.checkpoint, options.upstream)
