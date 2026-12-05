"""Measure 8B FSDP checkpoint materialization with full-sized AdamW moments."""
import ctypes
import gc
import os
import sys
from functools import partial

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardedStateDictConfig, StateDictType
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from transformers import AutoConfig, AutoModelForTokenClassification
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer
from verl.workers.critic_checkpoint_memory import critic_phase


def init(module):
    module.to_empty(device=torch.cuda.current_device(), recurse=False)
    with torch.no_grad():
        for param in module.parameters(recurse=False):
            param.zero_()


def trim():
    torch.cuda.synchronize()
    gc.collect()
    torch._C._host_emptyCache()
    ctypes.CDLL(None).malloc_trim(0)


if __name__ == "__main__":
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        config = AutoConfig.from_pretrained(sys.argv[1], local_files_only=True)
        config.num_labels = 1
        with torch.device("meta"):
            model = AutoModelForTokenClassification.from_config(config).to(dtype=torch.float32)
        model = FSDP(model, device_id=torch.cuda.current_device(), param_init_fn=init,
                     auto_wrap_policy=partial(transformer_auto_wrap_policy,
                                              transformer_layer_cls={Qwen3DecoderLayer}))
        optimizer = torch.optim.AdamW(model.parameters(), foreach=False)
        for param in model.parameters():
            optimizer.state[param] = {
                "step": torch.tensor(1.0),
                "exp_avg": torch.full_like(param, 0.125, device="cpu"),
                "exp_avg_sq": torch.full_like(param, 0.25, device="cpu"),
            }
        critic_phase("scale_optimizer", optimizer.state_dict())
        for name, offload in (("baseline", True), ("stream", False)):
            trim()
            dist.barrier()
            critic_phase(f"scale_{name}_enter")
            with FSDP.state_dict_type(model, StateDictType.SHARDED_STATE_DICT,
                                      ShardedStateDictConfig(offload_to_cpu=offload)):
                state = model.state_dict()
            dist.barrier()
            critic_phase(f"scale_{name}_ready", state)
            del state
            trim()
            dist.barrier()
            critic_phase(f"scale_{name}_released")
    finally:
        dist.destroy_process_group()
