"""Critic checkpoint instrumentation without retaining state-dict tensors."""
import torch
from torch.distributed._shard.sharded_tensor import ShardedTensor
from torch.distributed.tensor import DTensor

from verl.workers.actor_offload_memory import snapshot


def storage_bytes(state):
    seen = {}

    def visit(obj):
        if isinstance(obj, ShardedTensor):
            for shard in obj.local_shards():
                visit(shard.tensor)
        elif isinstance(obj, DTensor):
            visit(obj.to_local())
        elif isinstance(obj, torch.Tensor):
            storage = obj.untyped_storage()
            seen[(obj.device, storage.data_ptr())] = storage.nbytes()
        elif isinstance(obj, dict):
            for value in obj.values():
                visit(value)
        elif isinstance(obj, (tuple, list)):
            for value in obj:
                visit(value)

    visit(state)
    return sum(seen.values())


def critic_phase(stage, state=None):
    snapshot(f"checkpoint_{stage}", torch.distributed.get_rank(), role="critic", state_bytes=storage_bytes(state))
