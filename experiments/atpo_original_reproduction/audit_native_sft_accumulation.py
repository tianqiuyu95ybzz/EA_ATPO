"""Run the unchanged upstream step on a tiny CPU surrogate; no FSDP/GPU claim."""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
import time

import torch

PINNED_BLOB = "9e65fe6be6a107512d9f05d17c5b820b5291678b"


def load_upstream_step(path):
    data = path.read_bytes()
    oid = hashlib.sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False).hexdigest()
    if oid != PINNED_BLOB:
        raise ValueError("unexpected upstream trainer blob")
    parsed = ast.parse(data)
    cls = next(node for node in parsed.body if isinstance(node, ast.ClassDef) and node.name == "FSDPSFTTrainer")
    compute = next(node for node in cls.body if getattr(node, "name", "") == "_compute_loss_and_backward")
    if not any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
               and node.func.attr == "backward" for node in ast.walk(compute)):
        raise ValueError("expected in-method backward is absent")
    step = next(node for node in cls.body if getattr(node, "name", "") == "training_step")
    if any(isinstance(node, ast.Attribute) and node.attr == "no_sync" for node in ast.walk(step)):
        raise ValueError("unexpected no_sync boundary")
    namespace = {
        "time": time, "torch": torch, "TensorDict": object, "logger": None,
        "log_gpu_memory_usage": lambda *args, **kwargs: None,
        "is_cuda_available": False, "is_npu_available": False,
    }
    exec(compile(ast.Module(body=[step], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["training_step"]


def probe(native_step, count):
    weight = torch.nn.Parameter(torch.tensor(0.5, dtype=torch.float64))
    targets = torch.arange(1, count + 1, dtype=torch.float64)
    initial_weight = weight.detach().clone()
    events = []
    norms = []

    class MockFSDP:
        def train(self):
            return None

        def clip_grad_norm_(self, max_norm):
            events.append("clip")
            result = torch.nn.utils.clip_grad_norm_([weight], max_norm=max_norm)
            norms.append(float(result))
            return result

    class AdamWProbe(torch.optim.AdamW):
        def step(self, closure=None):
            events.append("optimizer")
            return super().step(closure)

    class Batch:
        def split(self, size):
            return list(targets.split(size))

    def backward(batch):
        events.append("forward")
        loss = (weight - batch).square().mean()
        loss.backward()
        events.append("backward")
        return loss

    optimizer = AdamWProbe([weight], lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 0.5 ** step)
    original_scheduler_step = scheduler.step

    def advance():
        events.append("scheduler")
        return original_scheduler_step()

    scheduler.step = advance
    reference_weight = initial_weight.clone().requires_grad_(True)
    ref_loss = (reference_weight - targets).square().mean()
    ref_norm = float(torch.autograd.grad(ref_loss, reference_weight)[0].abs())
    training = SimpleNamespace(
        fsdp_model=MockFSDP(), optimizer=optimizer, lr_scheduler=scheduler, device_name="cpu",
        config=SimpleNamespace(data=SimpleNamespace(micro_batch_size_per_gpu=1),
                               model=SimpleNamespace(strategy="fsdp"),
                               optim=SimpleNamespace(clip_grad=1.0)),
        _compute_loss_and_backward=backward,
    )
    metrics = native_step(training, Batch())
    if events != ["forward", "backward"] * count + ["clip", "optimizer", "scheduler"]:
        raise RuntimeError("unexpected order or number of native step calls")
    if not (norms[0] > 0 and math.isclose(norms[0], count * ref_norm, rel_tol=1e-7)
            and math.isclose(metrics["train/loss"], ref_loss.item(), rel_tol=1e-7)
            and weight.detach().item() != initial_weight.item()):
        raise ValueError("unexpected gradient scaling or parameter update")
    adam_step = int(optimizer.state[weight]["step"].item())
    if adam_step != 1 or scheduler.last_epoch != 1:
        raise ValueError("optimizer and scheduler must advance once")
    return {
        "microbatches": count, "forwards": count, "backwards": count,
        "logged_loss": metrics["train/loss"], "combined_mean_loss": ref_loss.item(),
        "native_raw_gradient_norm": norms[0], "combined_mean_gradient_norm": ref_norm,
        "norm_ratio": norms[0] / ref_norm, "clip_after_all_backwards": True,
        "adamw_steps": adam_step, "scheduler_steps": scheduler.last_epoch,
        "toy_parameter_changed": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trainer", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    native = load_upstream_step(args.trainer)
    print(json.dumps({
        "scope": "native_step_CPU_toy_loss_only",
        "upstream_blob": PINNED_BLOB,
        "gpu_fsdp_executed": False,
        "real_qwen3_batch_128_update": False,
        "cases": [probe(native, count) for count in (2, 8, 64)],
    }, indent=2, sort_keys=True))
