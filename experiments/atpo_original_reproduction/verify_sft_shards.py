"""Check self-produced FSDP smoke shards without running another update."""
import json
from pathlib import Path
import sys
import zipfile

from safetensors import safe_open
import torch
import torch.distributed as dist

root, base = [Path(arg).resolve() for arg in sys.argv[1:]]
dist.init_process_group("gloo")
try:
    rank = dist.get_rank()
    if dist.get_world_size() != 2:
        raise ValueError("expected the smoke's original FSDP world size")
    path = root / f"model_world_size_2_rank_{rank}.pt"
    with zipfile.ZipFile(path) as archive:
        assert any(item.endswith("/data.pkl") for item in archive.namelist())
    state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    index = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    changed = 0
    for key in ("model.layers.0.self_attn.q_proj.weight", "model.layers.10.mlp.down_proj.weight",
                "model.layers.30.self_attn.o_proj.weight"):
        value = state[key]
        if len(value.placements) != 1 or not value.placements[0].is_shard():
            raise ValueError("unexpected checkpoint placement")
        assert value.device_mesh.mesh.tolist() == [0, 1]
        dim = value.placements[0].dim
        assert value.shape[dim] % 2 == 0
        width = value.shape[dim] // 2
        section = tuple(slice(rank*width, (rank+1)*width) if i == dim else slice(None)
                        for i in range(value.ndim))
        saved = value.to_local()
        with safe_open(base / index[key], framework="pt", device="cpu") as handle:
            original = handle.get_slice(key)[section].to(saved.dtype)
        assert saved.shape == original.shape and torch.isfinite(saved).all()
        changed += int(torch.count_nonzero(saved != original))
    count = torch.tensor(changed, dtype=torch.int64)
    dist.all_reduce(count)
    assert count.item() > 0, "sampled tensors did not change relative to Base"
    print(f"ATPO_SHARD_PASS rank={rank} keys={len(state)} changed_values_across_ranks={count.item()}", flush=True)
finally:
    dist.destroy_process_group()
