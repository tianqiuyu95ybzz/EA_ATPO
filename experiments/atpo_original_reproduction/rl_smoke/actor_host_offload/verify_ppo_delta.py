"""Verify sampled checkpoint deltas and AdamW steps without GPU training."""

import json
from pathlib import Path
import sys

from safetensors import safe_open
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor
from torch.distributed._shard.sharded_tensor import ShardedTensor
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset


KEYS = (
    "model.layers.0.self_attn.q_proj.weight",
    "model.layers.10.mlp.down_proj.weight",
    "model.layers.30.self_attn.o_proj.weight",
)


def verify(root, base, rank):
    state = torch.load(root / f"model_world_size_2_rank_{rank}.pt",
                       map_location="cpu", weights_only=False, mmap=True)
    changes = {}
    with safe_open(base, framework="pt", device="cpu") as original:
        for key in KEYS:
            value = state[key]
            if isinstance(value, ShardedTensor):
                parts = [(item.tensor, item.metadata.shard_offsets) for item in value.local_shards()]
            elif isinstance(value, DTensor):
                _, offset = compute_local_shape_and_global_offset(value.shape, value.device_mesh, value.placements)
                parts = [(value.to_local(), offset)]
            else:
                raise TypeError(type(value))
            changes[key] = 0
            for saved, offset in parts:
                section = tuple(slice(o, o + n) for o, n in zip(offset, saved.shape, strict=True))
                initial = original.get_slice(key)[section].to(saved.dtype)
                if saved.shape != initial.shape or not torch.isfinite(saved).all().item():
                    raise ValueError("Invalid checkpoint parameter shard")
                changes[key] += int(torch.count_nonzero(saved != initial))
    optim = torch.load(root / f"optim_world_size_2_rank_{rank}.pt",
                       map_location="cpu", weights_only=False, mmap=True)
    steps = [float(item["step"]) for item in optim["state"].values() if "step" in item]
    if not steps or min(steps) < 1:
        raise ValueError("Checkpoint does not contain completed optimizer steps")
    total = torch.tensor(sum(changes.values()))
    dist.all_reduce(total)
    if not total.item():
        raise ValueError("No sampled parameter changed")
    return {"role": root.name, "rank": rank, "changed_values_across_ranks": total.item(),
            "local_changed_values": changes, "adam_steps_min": min(steps), "adam_steps_max": max(steps)}


if __name__ == "__main__":
    checkpoint, base = map(Path, sys.argv[1:3])
    dist.init_process_group("gloo")
    try:
        for role in (sys.argv[3:] or ("actor", "critic")):
            print(json.dumps(verify(checkpoint / role, base, dist.get_rank())), flush=True)
    finally:
        dist.destroy_process_group()
