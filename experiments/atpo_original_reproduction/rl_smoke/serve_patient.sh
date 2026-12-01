#!/usr/bin/env bash
set -euo pipefail
umask 077
run=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
model=${1:?supply original Qwen3-8B model snapshot path}
test -s "$run/patient.key"
test -s "$model/config.json"
export PATH="/data1/tianqiuyu/anaconda3/envs/atpo-cu130/bin:/usr/local/cuda-13.0/bin:$PATH"
export CUDA_HOME=/usr/local/cuda-13.0
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MAX_JOBS=2
exec python -m sglang.launch_server --model-path "$model" \
  --served-model-name med-qwen3-8b-instruct-test --host 127.0.0.1 --port 18761 \
  --api-key "$(cat "$run/patient.key")" \
  --tp 1 --context-length 4096 --mem-fraction-static 0.24 \
  --max-running-requests 4 --disable-cuda-graph \
  --attention-backend triton --sampling-backend pytorch
