"""Compare native FSDP gradients and AdamW with and without split vocabulary units."""
import copy
import json
import sys
from functools import partial

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer

from actor_vocab_wrap import split_vocab_policy, unit_layout


def run(initial, split):
    model = copy.deepcopy(initial)
    policy = partial(transformer_auto_wrap_policy, transformer_layer_cls={Qwen3DecoderLayer})
    if split:
        policy = split_vocab_policy(model, policy)
    model = FSDP(model, auto_wrap_policy=policy, device_id=torch.cuda.current_device(),
                 mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32),
                 backward_prefetch=None)
    baseline = {name: tensor.cpu().clone() for name, tensor in model.state_dict().items()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)
    torch.cuda.reset_peak_memory_stats()
    ids = (torch.arange(24, device="cuda").view(2, 12) + 7 * dist.get_rank()) % 256
    loss = model(input_ids=ids, labels=ids, use_cache=False).loss
    loss.backward()
    gradients = {}
    for prefix, unit in model.named_modules():
        if not isinstance(unit, FSDP) or unit._handle is None:
            continue
        flat = unit._handle.flat_param
        prefix = prefix.replace("_fsdp_wrapped_module.", "")
        shards = [torch.empty_like(flat.grad) for _ in range(dist.get_world_size())]
        dist.all_gather(shards, flat.grad)
        offset = 0
        for key, count, shape in zip(flat._fqns, flat._numels, flat._shapes, strict=True):
            name = f"{prefix}.{key}" if prefix else key
            gradients[name] = torch.cat(shards)[offset:offset + count].view(shape).cpu()
            offset += count
    optimizer.step()
    steps = {int(state["step"]) for state in optimizer.state.values()}
    assert steps == {1}
    final = {name: tensor.cpu().clone() for name, tensor in model.state_dict().items()}
    return loss.item(), gradients, final, baseline, unit_layout(model, 2), torch.cuda.max_memory_allocated()


if __name__ == "__main__":
    torch.cuda.set_device(int(__import__("os").environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    torch.manual_seed(20261205)
    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=256, hidden_size=64, intermediate_size=128,
                                         num_hidden_layers=2, num_attention_heads=4,
                                         num_key_value_heads=2, head_dim=16, tie_word_embeddings=False))
    a, b = run(model, False), run(model, True)
    torch.testing.assert_close(a[0], b[0], atol=2e-4, rtol=1e-4)
    diffs = []
    for left, right in [(a[1], b[1]), (a[2], b[2])]:
        assert left.keys() == right.keys()
        for name in left:
            torch.testing.assert_close(left[name], right[name], atol=4e-5, rtol=1e-4, msg=name)
        diffs.append(max(float((left[k] - right[k]).abs().max()) for k in left))
    assert any(torch.count_nonzero(b[2][k] - b[3][k]) for k in b[2])
    if dist.get_rank() == 0:
        print(json.dumps({"loss": [a[0], b[0]], "grad_and_weight_max_abs": diffs,
                          "allocated_peak_bytes": [a[5], b[5]], "old_units": a[4], "new_units": b[4]}), flush=True)
    dist.destroy_process_group()
