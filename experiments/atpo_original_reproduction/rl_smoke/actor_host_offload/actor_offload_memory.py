"""Optional host-memory telemetry and cache release for the two-rank smoke."""

import ctypes
import gc
import os
from pathlib import Path
from time import time

import torch


def _bytes(fields, key):
    return int(fields.get(key, "0").split()[0]) * 1024


def snapshot(stage, rank):
    root = Path("/sys/fs/cgroup/user.slice") / f"user-{os.getuid()}.slice"
    memory = dict(line.split() for line in (root / "memory.stat").read_text().splitlines())
    proc = dict(line.split(":", 1) for line in
                Path("/proc/self/smaps_rollup").read_text().splitlines() if ":" in line)
    host = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    pinned = torch.cuda.host_memory_stats()
    shm = os.statvfs("/dev/shm")
    values = {
        "rss": _bytes(proc, "Rss"), "pss": _bytes(proc, "Pss"),
        "uss": _bytes(proc, "Private_Clean") + _bytes(proc, "Private_Dirty"),
        "process_swap": _bytes(proc, "Swap"), "available": _bytes(host, "MemAvailable"),
        "cg_anon": int(memory["anon"]), "cg_file_excl_shmem": int(memory["file"]) - int(memory["shmem"]),
        "cg_shmem": int(memory["shmem"]), "cg_current": int((root / "memory.current").read_text()),
        "cg_swap": int((root / "memory.swap.current").read_text()),
        "dev_shm_used": (shm.f_blocks - shm.f_bfree) * shm.f_frsize,
        "pinned": pinned.get("allocated_bytes.current", -1),
    }
    stats = " ".join(f"{key}_mib={n / 2**20:.1f}" for key, n in values.items())
    print(f"ATPO_PPO_PHASE ts={time():.3f} pid={os.getpid()} event=worker.actor_host_{stage} rank={rank} {stats}", flush=True)


def trim_before_offload(rank):
    snapshot("before_trim", rank)
    torch.cuda.synchronize()
    gc.collect()
    torch._C._host_emptyCache()
    ctypes.CDLL(None).malloc_trim(0)
    snapshot("after_trim", rank)
