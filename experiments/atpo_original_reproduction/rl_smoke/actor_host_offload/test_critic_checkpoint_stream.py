"""Two-rank check of native checkpoint object lifetime and same-layout restart."""
import os
import sys
import weakref
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer

from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
from verl.utils.fsdp_utils import load_fsdp_model_to_gpu, offload_fsdp_model_to_cpu
from verl.workers.actor_offload_memory import trim_before_offload
from verl.workers.actor_vocab_wrap import split_vocab_policy
from verl.workers.critic_checkpoint_memory import critic_phase


class ProcessorStub:
    def save_pretrained(self, path):
        Path(path, "processor-test.txt").write_text("checkpoint test\n")


def check(root, role):
    config = Qwen3Config(vocab_size=128, hidden_size=32, intermediate_size=64,
                        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                        head_dim=8, tie_word_embeddings=False)
    base = Qwen3ForCausalLM(config)
    policy = partial(transformer_auto_wrap_policy, transformer_layer_cls={Qwen3DecoderLayer})
    if role == "actor":
        policy = split_vocab_policy(base, policy)
    model = FSDP(base, auto_wrap_policy=policy, device_id=torch.cuda.current_device(),
                 backward_prefetch=None, sync_module_states=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=0.5)
    manager = FSDPCheckpointManager(model, optimizer, scheduler, ProcessorStub())
    ids = torch.arange(16, device="cuda").view(2, 8)
    model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    scheduler.step()
    expected = [p.detach().clone() for p in model.parameters()]
    expected_state = {p: {k: v.clone() for k, v in state.items()}
                      for p, state in optimizer.state.items()}
    expected_lr = scheduler.state_dict()
    rng = torch.get_rng_state().clone()
    original_save = torch.save
    model_copy = None

    def observe_save(obj, target, *args, **kwargs):
        nonlocal model_copy
        name = Path(target).name
        if name.startswith("model_"):
            model_copy = weakref.ref(obj)
        elif name.startswith("optim_"):
            assert model_copy is not None and model_copy() is None
        return original_save(obj, target, *args, **kwargs)

    with patch.object(torch, "save", observe_save):
        manager.save_checkpoint(str(root / role), global_step=1, stream_model=role == "critic",
                                phase=critic_phase if role == "critic" else None)
    if role == "actor":
        trim_before_offload(dist.get_rank(), prefix="checkpoint_")
        dist.barrier()
        offload_fsdp_model_to_cpu(model, non_blocking=False)
        assert all(p.device.type == "cpu" for p in model.parameters())
        load_fsdp_model_to_gpu(model)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    optimizer.state.clear()
    scheduler.step()
    torch.rand(3)
    manager.load_checkpoint(str(root / role), mmap_state=role == "critic")
    for param, saved in zip(model.parameters(), expected, strict=True):
        torch.testing.assert_close(param, saved, rtol=0, atol=0)
        for key, value in expected_state[param].items():
            torch.testing.assert_close(optimizer.state[param][key], value, rtol=0, atol=0)
    assert scheduler.state_dict() == expected_lr and torch.equal(torch.get_rng_state(), rng)
    print(f"verified role={role} rank={dist.get_rank()} model_release=pass restore=pass", flush=True)


if __name__ == "__main__":
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        torch.manual_seed(20261205)
        for role in ("actor", "critic"):
            check(Path(sys.argv[1]), role)
    finally:
        dist.destroy_process_group()
