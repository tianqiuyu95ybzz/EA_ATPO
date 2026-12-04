# Actor host-memory smoke reproduction

The tested checkout is original ATPO `25af83688c06917f94245a4db06be7d0924c090c` with the existing RL Smoke patches, including the synchronized rollout lifecycle, resident Reference release, and serial Critic AdamW transfer. The source was copied into an independent run directory on 63 and the Actor host trim applied there.

- Install `actor_offload_memory.py` at `pinned/codes/verl/workers/actor_offload_memory.py`, then apply `smoke_actor_host_trim.patch` and `smoke_actor_no_backward_prefetch.patch` inside `pinned/codes`.
- The preceding Actor smoke also uses native Actor AdamW `foreach=False` behind `ATPO_SMOKE_ACTOR_NO_FOREACH=1`. Set `foreach=False if os.environ.get("ATPO_SMOKE_ACTOR_NO_FOREACH") == "1" else None` in the existing Actor AdamW constructor.
- Place the launcher and both watchdog modules in the isolated run root. Use the existing restricted two-case parquet, formal SFT and patient service credentials already configured on 63.
- Patient service `atpo-patient-tp2-compact` listens on localhost port 18763. The service uses the original Qwen3-8B patient weights, TP=2, context 4096, four requests, a 24,576-token KV pool, chunked prefill 4096, max prefill 8192, and both CUDA graph modes disabled. This run does not reconfigure it.

```bash
ATPO_REF_GPU_RESIDENT=1 \
ATPO_RELEASE_SMOKE_REFERENCE=1 \
ATPO_SMOKE_CRITIC_NO_FOREACH=1 \
ATPO_SMOKE_RELEASE_ROLLOUT_KV=1 \
ATPO_SMOKE_RELEASE_ROLLOUT_WEIGHTS=1 \
ATPO_SMOKE_BLOCKING_OFFLOAD=1 \
ATPO_SMOKE_KEEP_CRITIC_AFTER_STEP=1 \
ATPO_SMOKE_SERIAL_CRITIC_OFFLOAD=1 \
ATPO_SMOKE_ACTOR_NO_FOREACH=1 \
ATPO_SMOKE_TRIM_ACTOR_HOST=1 \
ATPO_SMOKE_ACTOR_NO_BACKWARD_PREFETCH=1 \
python3 -B closure_watchdog.py
```

The memory guard uses 230 GiB of account usage and 30 GiB of host available memory. The worker instrumentation records the parameter and optimizer phases and distinguishes cgroup regular file pages from shared memory. Adam state checks log scalar step ranges only. Checkpoints and full logs stay on 63.
