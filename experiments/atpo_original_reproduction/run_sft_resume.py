"""Native ATPO SFT checkpoint recovery test with two separate Trainer processes."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from run_sft_smoke import RenderedTokenizer


class PauseAfterCheckpoint(Exception):
    pass


class AccumulationProbeComplete(Exception):
    pass


def prepare(a):
    import pandas as pd
    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    rows = []
    with (a.upstream / "dataset/sft_training_data.jsonl").open() as source:
        for line in source:
            row = json.loads(line)
            prompt, response = (row[k] for k in ("prompt", "response"))
            if sum(len(tokenizer(text, add_special_tokens=False).input_ids) for text in (prompt, response)) <= 1024:
                rows.append(row)
            if len(rows) == 6:
                break
    if len(rows) != 6:
        raise RuntimeError("expected six engineering records")
    for name, records in [("resume_train", rows[:4]), ("resume_val", rows[4:])]:
        path = a.data / f"{name}.parquet"
        if path.exists():
            raise FileExistsError(path)
        pd.DataFrame(records).to_parquet(path, index=False)


def fingerprint_batch(ids):
    return hashlib.sha256(ids.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]


def optimizer_snapshot(optimizer):
    entries = [v for v in optimizer.state.values() if "step" in v and "exp_avg" in v]
    steps = {int(v["step"].item()) for v in entries}
    probe = hashlib.sha256()
    for entry in entries:
        vector = entry["exp_avg"].flatten()
        sampled = vector[:min(vector.numel(), 32)].detach().cpu().view(torch.uint8)
        probe.update(sampled.numpy().tobytes())
    return {"slots": len(entries), "steps": sorted(steps), "moments": probe.hexdigest()}


def memory_snapshot(rank):
    with open("/proc/self/status") as status:
        rss = next(int(line.split()[1]) for line in status if line.startswith("VmHWM:"))
    return {"max_rss_kib": rss, "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated(rank) // 2**20,
            "gpu_peak_reserved_mib": torch.cuda.max_memory_reserved(rank) // 2**20}


def run(a, config):
    from omegaconf import OmegaConf
    from torch.distributed.fsdp import FullyShardedDataParallel
    from verl.trainer import fsdp_sft_trainer as trainer

    rank = int(os.environ["LOCAL_RANK"])
    phase = a.phase
    formal = phase == "formal"
    probe = phase == "probe"
    production_memory = formal or probe
    settings = dict(config["formal" if production_memory else "smoke"])
    if probe:
        settings.update(global_batch_size=2 * a.microbatches, microbatch_per_gpu=1,
                        epochs=1, warmup_ratio=0.0, steps=1, save_freq=-1)
    cap = settings.get("max_gpu_allocator_gib", config["max_gpu_allocator_gib"])
    min_free = cap + 12
    torch.cuda.set_device(rank)
    free, total = torch.cuda.mem_get_info(rank)
    if free < min_free * 2**30 or int(os.environ["WORLD_SIZE"]) != 2:
        raise RuntimeError("GPU headroom or world size insufficient")
    torch.cuda.set_per_process_memory_fraction(cap * 2**30 / total, rank)
    torch.backends.cuda.enable_flash_sdp(False)
    cls = trainer.FSDPSFTTrainer
    load_model = AutoModelForCausalLM.from_pretrained
    make_dataset = trainer.create_sft_dataset
    original_save = cls.save_checkpoint
    original_load = cls.load_checkpoint
    original_step = cls.training_step
    original_clip = FullyShardedDataParallel.clip_grad_norm_
    torch_save = torch.save

    def receipt(event, **fields):
        print("ATPO_RECEIPT " + json.dumps({"event": event, "rank": rank, **fields}, sort_keys=True), flush=True)

    def sdpa(*args, **kwargs):
        if kwargs.pop("attn_implementation", None) != "flash_attention_2":
            raise ValueError("upstream attention call changed")
        return load_model(*args, attn_implementation="sdpa", **kwargs)

    def observed_save(payload, target, *args, **kwargs):
        start = perf_counter()
        result = torch_save(payload, target, *args, **kwargs)
        if isinstance(target, (str, Path)) and Path(target).name.endswith(".pt"):
            path = Path(target)
            with path.open("rb") as handle:
                os.fsync(handle.fileno())
            receipt("payload_saved", name=path.name, bytes=path.stat().st_size,
                    seconds=round(perf_counter() - start, 3), **memory_snapshot(rank))
        return result

    def save(self, step):
        started = perf_counter()
        original_save(self, step)
        torch.distributed.barrier()
        receipt("checkpoint_complete", step=step, seconds=round(perf_counter()-started, 3),
                scheduler_epoch=self.lr_scheduler.last_epoch, lr=self.optimizer.param_groups[0]["lr"],
                optimizer=optimizer_snapshot(self.optimizer) if not formal else {}, **memory_snapshot(rank))
        if phase == "save":
            if step != 1:
                raise ValueError("save phase advanced unexpectedly")
            raise PauseAfterCheckpoint

    def load(self):
        result = original_load(self)
        if phase == "resume":
            path = a.checkpoint / "global_step_1" / f"extra_state_world_size_2_rank_{rank}.pt"
            expected = torch.load(path, map_location="cpu", weights_only=False)["rng"]
            actual = self.checkpoint_manager.get_rng_state()
            assert torch.equal(expected["cpu"], actual["cpu"]) and torch.equal(expected["cuda"], actual["cuda"])
            assert expected["random"] == actual["random"]
            assert expected["numpy"][0] == actual["numpy"][0] and np.array_equal(expected["numpy"][1], actual["numpy"][1])
            assert expected["numpy"][2:] == actual["numpy"][2:]
            snapshot = optimizer_snapshot(self.optimizer)
            assert self.resume_global_step == self.lr_scheduler.last_epoch == 1 and snapshot["steps"] == [1]
            receipt("resume_restored", global_step=self.resume_global_step, scheduler_epoch=self.lr_scheduler.last_epoch,
                    lr=self.optimizer.param_groups[0]["lr"], optimizer=snapshot, rng_match=True)
        return result

    def probe_step(self, data):
        original_backward = self._compute_loss_and_backward
        allocations = []
        optimizer_steps = 0
        samples = []

        def observe_backward(*args, **kwargs):
            loss = original_backward(*args, **kwargs)
            allocations.append(torch.cuda.memory_allocated(rank) // 2**20)
            return loss

        def before_update(optimizer, args, kwargs):
            for group in optimizer.param_groups:
                for param in group["params"]:
                    if param.grad is None or not param.numel():
                        continue
                    with torch.no_grad():
                        sample = param.detach().flatten()[::max(1, param.numel() // 1024)]
                        samples.append((sample, sample.clone()))

        def after_update(optimizer, args, kwargs):
            nonlocal optimizer_steps
            optimizer_steps += 1

        pre = self.optimizer.register_step_pre_hook(before_update)
        post = self.optimizer.register_step_post_hook(after_update)
        self._compute_loss_and_backward = observe_backward
        try:
            before = self.lr_scheduler.last_epoch
            lr = self.optimizer.param_groups[0]["lr"]
            torch.cuda.reset_peak_memory_stats(rank)
            result = original_step(self, data)
        finally:
            pre.remove()
            post.remove()
            self._compute_loss_and_backward = original_backward

        changed = sum(torch.count_nonzero(current != old).item() for current, old in samples)
        state = optimizer_snapshot(self.optimizer)
        if (len(allocations) != a.microbatches or optimizer_steps != 1
                or self.lr_scheduler.last_epoch != before + 1 or lr <= 0
                or not math.isfinite(result["train/loss"]) or not changed or state["steps"] != [1]):
            raise RuntimeError("microbatch accumulation did not pass")
        receipt("accumulation_probe_pass", microbatches_per_rank=len(allocations),
                global_batch_size=settings["global_batch_size"], loss=result["train/loss"],
                optimizer_steps=optimizer_steps, optimizer=state, sampled_values_changed=changed,
                scheduler_epoch=self.lr_scheduler.last_epoch, lr_used=lr,
                gpu_allocated_after_backward_mib=allocations, **memory_snapshot(rank))
        torch.distributed.barrier()
        raise AccumulationProbeComplete

    def step(self, data):
        if probe:
            return probe_step(self, data)
        if not formal:
            position = int(phase == "resume")
            index = list(self.train_sampler)[position]
            expected = fingerprint_batch(self.train_dataset[index]["input_ids"])
            actual = fingerprint_batch(data["input_ids"][0])
            if expected != actual:
                raise RuntimeError("native data loader failed to resume the expected batch")
            receipt("batch_match", position=position, fingerprint=actual)
        before = self.optimizer.param_groups[0]["lr"]
        result = original_step(self, data)
        if not math.isfinite(result["train/loss"]):
            raise RuntimeError("nonfinite SFT loss")
        snapshot = optimizer_snapshot(self.optimizer) if not formal else {}
        if not formal:
            assert snapshot["steps"] == [1 + int(phase == "resume")] and before > 0
        receipt("update", scheduler_epoch=self.lr_scheduler.last_epoch, lr_used=before,
                lr_next=self.optimizer.param_groups[0]["lr"], loss=result["train/loss"],
                optimizer=snapshot, **memory_snapshot(rank))
        return result

    def clip(self, *args, **kwargs):
        tensor = original_clip(self, *args, **kwargs)
        norm = tensor.item()
        if not math.isfinite(norm) or norm <= 0:
            raise RuntimeError("invalid gradient norm")
        receipt("gradient", norm=norm)
        # Preserve the type and device expected by the upstream trainer.
        return tensor

    AutoModelForCausalLM.from_pretrained = staticmethod(sdpa)
    trainer.create_sft_dataset = lambda files, cfg, tokenizer: make_dataset(files, cfg, RenderedTokenizer(tokenizer))
    cls.save_checkpoint, cls.load_checkpoint, cls.training_step = save, load, step
    FullyShardedDataParallel.clip_grad_norm_ = clip
    torch.save = observed_save

    cfg = OmegaConf.load(a.upstream / "codes/verl/trainer/config/sft_trainer.yaml")
    cfg.data.train_files = str(a.train if production_memory else a.data / "resume_train.parquet")
    cfg.data.val_files = str(a.data / "resume_val.parquet")
    cfg.data.prompt_key = "prompt"
    cfg.data.response_key = "response"
    cfg.data.train_batch_size = settings["global_batch_size"]
    cfg.data.micro_batch_size_per_gpu = settings["microbatch_per_gpu"]
    cfg.data.max_length = settings["max_length"]
    cfg.model.partial_pretrain = str(a.model)
    cfg.model.fsdp_config.model_dtype = "bf16"
    cfg.model.strategy = "fsdp"
    # FSDP1 CPU offload is safe for this one-microbatch smoke only.
    # The native VeRL loop does not yield a no_sync boundary for accumulation.
    cfg.model.fsdp_config.cpu_offload = not production_memory
    cfg.model.fsdp_config.offload_params = not production_memory
    cfg.optim.warmup_steps_ratio = settings["warmup_ratio"]
    cfg.trainer.default_local_dir = str(a.checkpoint)
    cfg.trainer.project_name = "atpo-original-reproduction"
    cfg.trainer.experiment_name = {"formal": "official-sft", "probe": "accumulation-probe"}.get(phase, "resume-smoke")
    cfg.trainer.total_epochs = settings["epochs"]
    cfg.trainer.total_training_steps = None if formal else settings["steps"]
    cfg.trainer.logger = ["console"]
    cfg.trainer.save_freq = settings["save_freq"]
    if formal:
        cfg.trainer.max_ckpt_to_keep = settings["max_ckpt_to_keep"]
    cfg.trainer.test_freq = -1
    cfg.trainer.n_gpus_per_node = 2
    cfg.trainer.resume_mode = "auto" if formal else ("resume_path" if phase == "resume" else "disable")
    cfg.trainer.resume_from_path = str(a.checkpoint / "global_step_1") if phase == "resume" else None
    cfg.trainer.checkpoint.save_contents = config["checkpoint_contents"]
    if rank == 0:
        OmegaConf.save(cfg, a.data / f"resolved_{phase}.yaml", resolve=True)

    try:
        trainer.run_sft(cfg)
    except PauseAfterCheckpoint:
        torch.distributed.destroy_process_group()
        receipt("intentional_pause", step=1)
    except AccumulationProbeComplete:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["prepare", "save", "resume", "probe", "formal"])
    for option in ("upstream", "model", "data", "checkpoint", "config"):
        parser.add_argument("--"+option, required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--train", type=Path)
    parser.add_argument("--microbatches", type=int, choices=[2, 8, 64])
    args = parser.parse_args()
    os.umask(0o077)
    config = json.loads(args.config.read_text())
    head = subprocess.check_output(["git","-C",str(args.upstream),"rev-parse","HEAD"],text=True).strip()
    if head != config["atpo_commit"]:
        raise ValueError("upstream commit mismatch")
    sys.path.insert(0, str(args.upstream / "codes"))
    if args.phase == "prepare":
        prepare(args)
    else:
        if args.phase in {"probe", "formal"} and args.train is None:
            parser.error("probe and formal modes require the official training parquet")
        if args.phase == "probe" and args.microbatches is None:
            parser.error("probe mode requires --microbatches")
        run(args, config)
