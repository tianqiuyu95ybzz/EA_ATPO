#!/usr/bin/env bash
set -euo pipefail
umask 077
run=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
project=$(dirname "$run")
export PATH="/data1/tianqiuyu/anaconda3/envs/atpo-cu130/bin:/usr/local/cuda-13.0/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_HOME=/usr/local/cuda-13.0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NCCL_RAS_ENABLE=0
export ATPO_PATIENT_URL=http://127.0.0.1:18763/v1/completions
export ATPO_PATIENT_KEY_FILE="$run/patient.key"
actor="$project/private/atpo-sft-formal-hf-20261201"
train="$run/data/train.parquet"
mode=${1:?use preview or run}
trace_args=()
if [[ ${ATPO_PPO_PHASE_TRACE:-0} == 1 ]]; then
  export ATPO_PPO_PHASE_TRACE
  trace_args=("+ray_kwargs.ray_init.runtime_env.env_vars.ATPO_PPO_PHASE_TRACE='1'")
fi
if [[ ${ATPO_REFERENCE_PREFLIGHT:-0} == 1 ]]; then
  if [[ ${ATPO_PPO_PHASE_TRACE:-0} != 1 ]]; then
    printf '%s\n' 'ATPO_REFERENCE_PREFLIGHT requires ATPO_PPO_PHASE_TRACE=1' >&2
    exit 2
  fi
  trace_args+=("+ray_kwargs.ray_init.runtime_env.env_vars.ATPO_REFERENCE_PREFLIGHT='1'")
fi
ref_param_offload=true
if [[ ${ATPO_REF_GPU_RESIDENT:-0} == 1 ]]; then
  ref_param_offload=false
  trace_args+=("+ray_kwargs.ray_init.runtime_env.env_vars.ATPO_REF_GPU_RESIDENT='1'")
fi
if [[ ${ATPO_RELEASE_SMOKE_REFERENCE:-0} == 1 ]]; then
  trace_args+=("+ray_kwargs.ray_init.runtime_env.env_vars.ATPO_RELEASE_SMOKE_REFERENCE='1'")
fi
if [[ ${ATPO_SMOKE_CRITIC_NO_FOREACH:-0} == 1 ]]; then
  trace_args+=("+ray_kwargs.ray_init.runtime_env.env_vars.ATPO_SMOKE_CRITIC_NO_FOREACH='1'")
fi
if [[ ${ATPO_SMOKE_RELEASE_ROLLOUT_KV:-0} == 1 ]]; then
  trace_args+=("+ray_kwargs.ray_init.runtime_env.env_vars.ATPO_SMOKE_RELEASE_ROLLOUT_KV='1'")
fi
if [[ ${ATPO_SMOKE_RELEASE_ROLLOUT_WEIGHTS:-0} == 1 ]]; then
  trace_args+=("+ray_kwargs.ray_init.runtime_env.env_vars.ATPO_SMOKE_RELEASE_ROLLOUT_WEIGHTS='1'")
fi
if [[ ${ATPO_SMOKE_BLOCKING_OFFLOAD:-0} == 1 ]]; then
  trace_args+=("+ray_kwargs.ray_init.runtime_env.env_vars.ATPO_SMOKE_BLOCKING_OFFLOAD='1'")
fi
if [[ ${ATPO_SMOKE_KEEP_CRITIC_AFTER_STEP:-0} == 1 ]]; then
  trace_args+=("+ray_kwargs.ray_init.runtime_env.env_vars.ATPO_SMOKE_KEEP_CRITIC_AFTER_STEP='1'")
fi
if [[ ${ATPO_SMOKE_SERIAL_CRITIC_OFFLOAD:-0} == 1 ]]; then
  trace_args+=("+ray_kwargs.ray_init.runtime_env.env_vars.ATPO_SMOKE_SERIAL_CRITIC_OFFLOAD='1'")
fi
if [[ ${ATPO_SMOKE_ACTOR_NO_FOREACH:-0} == 1 ]]; then
  trace_args+=("+ray_kwargs.ray_init.runtime_env.env_vars.ATPO_SMOKE_ACTOR_NO_FOREACH='1'")
fi
if [[ ${ATPO_SMOKE_TRIM_ACTOR_HOST:-0} == 1 ]]; then
  trace_args+=("+ray_kwargs.ray_init.runtime_env.env_vars.ATPO_SMOKE_TRIM_ACTOR_HOST='1'")
fi
if [[ ${ATPO_SMOKE_ACTOR_NO_BACKWARD_PREFETCH:-0} == 1 ]]; then
  trace_args+=("+ray_kwargs.ray_init.runtime_env.env_vars.ATPO_SMOKE_ACTOR_NO_BACKWARD_PREFETCH='1'")
fi
if [[ ${ATPO_SMOKE_SPLIT_ACTOR_VOCAB:-0} == 1 ]]; then
  trace_args+=("+ray_kwargs.ray_init.runtime_env.env_vars.ATPO_SMOKE_SPLIT_ACTOR_VOCAB='1'")
fi
if [[ ${ATPO_SMOKE_STREAM_CRITIC_CKPT:-0} == 1 ]]; then
  trace_args+=("+ray_kwargs.ray_init.runtime_env.env_vars.ATPO_SMOKE_STREAM_CRITIC_CKPT='1'")
fi
case "$mode" in
  preview) export CUDA_VISIBLE_DEVICES=; extra=(--cfg job);;
  run)
    test "$(cat "$run/log/patient_smoke.status")" = 0
    test ! -e "$run/log/ppo.log"
    test ! -e "$run/checkpoints"
    test "$(df -B1 --output=avail "$run" | tail -1)" -ge 130000000000
    export CUDA_VISIBLE_DEVICES=0,1
    patient_root=$(tmux list-panes -t atpo-patient-tp2-compact -F '#{pane_pid}')
    python - "$patient_root" <<'PY'
from pathlib import Path
import subprocess
import sys

root = int(sys.argv[1])
smi = ["nvidia-smi", "--format=csv,noheader,nounits"]
rows = [list(map(int, row.split(","))) for row in subprocess.check_output(
    smi + ["--query-gpu=index,memory.free,utilization.gpu"], text=True).splitlines()]
assert {row[0] for row in rows} == {0, 1} and all(row[1] >= 65536 and row[2] <= 25 for row in rows), rows
for pid in map(int, subprocess.check_output(smi + ["--query-compute-apps=pid"], text=True).split()):
    while pid not in (root, 1, 0):
        status = Path(f"/proc/{pid}/status").read_text().splitlines()
        pid = int(next(line.split()[1] for line in status if line.startswith("PPid:")))
    assert pid == root, "External compute process detected"
PY
    export SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=0
    extra=()
    ;;
  *) exit 2;;
esac
test -s "$train"
test -s "$actor/model.safetensors"
cd "$run/pinned/codes"
exec bash recipe/atpo/run.sh \
  "data.train_files=['$train']" "data.val_files=['$train']" \
  data.train_batch_size=2 data.max_response_length=3072 +data.apply_chat_template_kwargs.return_dict=false \
  "actor_rollout_ref.model.path=$actor" "critic.model.path=$actor" \
  actor_rollout_ref.model.use_remove_padding=false critic.model.use_remove_padding=false \
  actor_rollout_ref.actor.ppo_mini_batch_size=2 critic.ppo_mini_batch_size=2 \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=4096 \
  actor_rollout_ref.actor.fsdp_config.param_offload=true \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
  "actor_rollout_ref.ref.fsdp_config.param_offload=$ref_param_offload" \
  critic.model.fsdp_config.param_offload=true critic.model.fsdp_config.optimizer_offload=true \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.20 +actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend=triton \
  actor_rollout_ref.rollout.free_cache_engine=false actor_rollout_ref.rollout.load_format=safetensors \
  actor_rollout_ref.rollout.enforce_eager=true \
  actor_rollout_ref.rollout.multi_turn.max_assistant_turns=4 \
  actor_rollout_ref.rollout.agent.num_workers=1 \
  tree_search.M_trajectories=4 tree_search.N_candidates=2 \
  trainer.nnodes=1 trainer.n_gpus_per_node=2 trainer.critic_warmup=1 \
  trainer.total_training_steps=1 trainer.total_epochs=1 \
  trainer.val_before_train=false trainer.test_freq=-1 trainer.save_freq=1 \
  trainer.logger='[console]' trainer.resume_mode=disable \
  "trainer.default_local_dir=$run/checkpoints" \
  "trainer.rollout_data_dir=$run/rollouts" "trainer.validation_data_dir=$run/validation" \
  ray_kwargs.ray_init.num_cpus=12 +ray_kwargs.ray_init.object_store_memory=3221225472 \
  "${trace_args[@]}" "${extra[@]}"
