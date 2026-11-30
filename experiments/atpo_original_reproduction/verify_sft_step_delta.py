"""Compare trusted native smoke model shards across a real resumed update."""
import argparse
from pathlib import Path

import torch


def main(root):
    torch.set_num_threads(4)
    keys = ("model.layers.0.self_attn.q_proj.weight", "model.layers.10.mlp.down_proj.weight",
            "model.layers.30.self_attn.o_proj.weight")
    for rank in (0, 1):
        name = f"model_world_size_2_rank_{rank}.pt"
        before, after = [torch.load(root / f"global_step_{step}" / name, map_location="cpu",
                                  weights_only=False, mmap=True) for step in (1, 2)]
        if before.keys() != after.keys():
            raise ValueError("model checkpoint keys changed")
        changed = 0
        for key in keys:
            old = before[key].to_local()
            new = after[key].to_local()
            if old.shape != new.shape or not torch.isfinite(new).all():
                raise ValueError(f"invalid tensor {key}")
            changed += int(torch.count_nonzero(old != new))
        if changed <= 0:
            raise ValueError(f"sampled rank {rank} tensors did not change")
        print(f"STEP_DELTA_PASS rank={rank} changed={changed}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    main(p.parse_args().checkpoint)
