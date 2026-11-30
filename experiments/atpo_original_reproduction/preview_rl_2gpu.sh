#!/usr/bin/env bash
# Compose official ATPO configuration with hardware overrides. Does not start Ray or train.
set -euo pipefail
root=${1:?absolute official ATPO checkout}
actor=${2:?prospective verified SFT HF export path}
train=${3:?official RL train parquet path}
export CUDA_VISIBLE_DEVICES=''
cd "$root/codes"
bash recipe/atpo/run.sh \
  trainer.nnodes=1 \
  trainer.n_gpus_per_node=2 \
  "data.train_files=['$train']" \
  "actor_rollout_ref.model.path=$actor" \
  "critic.model.path=$actor" \
  actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.35 \
  actor_rollout_ref.rollout.free_cache_engine=true \
  actor_rollout_ref.actor.fsdp_config.param_offload=true \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
  actor_rollout_ref.ref.fsdp_config.param_offload=true \
  critic.model.fsdp_config.param_offload=true \
  critic.model.fsdp_config.optimizer_offload=true \
  --cfg job
