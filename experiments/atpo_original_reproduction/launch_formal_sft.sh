#!/usr/bin/env bash
set -euo pipefail
umask 077

run_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
project=$(dirname -- "$run_dir")
upstream="$project/upstream"
train="$project/data/sft_all_train.parquet"
model=$(sed -n 's/^  partial_pretrain: //p' "$project/checkpoint-resume-20261130/data/resolved_save.yaml")
py=/data1/tianqiuyu/anaconda3/envs/atpo-cu130/bin/python

test -x "$py"
test -r "$model/config.json"
expected=4d0a1398f8d5325c5beed4477c84786429a361a8e042b29857065096e93558ea
printf '%s  %s\n' "$expected" "$train" | sha256sum --check --status

exec 9>"$run_dir/log/formal.launch.lock"
flock -n 9
test ! -e "$run_dir/data/formal_checkpoint.path"
test ! -e "$run_dir/log/formal.log"
"$py" - "$run_dir/log" <<'PY'
import json
from pathlib import Path
import sys
log = Path(sys.argv[1])
for count in (2, 8, 64):
    assert (log / f"probe-{count}.status").read_text().strip() == "0"
    lines = (log / f"probe-{count}.log").read_text().splitlines()
    entries = [json.loads(line.split("ATPO_RECEIPT ", 1)[1]) for line in lines if line.startswith("ATPO_RECEIPT ")]
    passed = [e for e in entries if e["event"] == "accumulation_probe_pass"]
    gradients = [e for e in entries if e["event"] == "gradient"]
    assert len(passed) == len(gradients) == 2
    assert {e["rank"] for e in passed} == {0, 1}
    assert {e["rank"] for e in gradients} == {0, 1}
    assert all(e["global_batch_size"] == 2 * count and e["microbatches_per_rank"] == count
               and e["optimizer_steps"] == 1 and e["sampled_values_changed"] > 0 for e in passed)
PY

if test -d /data0/tianqiuyu && test -w /data0/tianqiuyu; then
  ssd_root=/data0/tianqiuyu
  test "$(findmnt -n -o TARGET -T "$ssd_root")" = /data0
else
  ssd_root=/var/tmp
  test "$(findmnt -n -o TARGET -T "$ssd_root")" = /
fi
available=$(df -B1 --output=avail "$ssd_root" | tail -1)
minimum=$((2 * 49160000000 + 12 * 1024 * 1024 * 1024))
test "$available" -ge "$minimum"

apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
test -z "$apps"
nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits \
  | awk -F, '{n++; if ($2+0<61440 || $3+0>25) bad=1} END {exit bad || n!=2}'

checkpoint=$(mktemp -d "$ssd_root/atpo-sft-formal.XXXXXXXX")
printf '%s\n' "$checkpoint" > "$run_dir/data/formal_checkpoint.path"
printf 'ATPO formal SFT is starting on %s\n' "$(date --iso-8601=seconds)"
printf 'Checkpoint directory %s\n' "$checkpoint"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NCCL_RAS_ENABLE=0 CUDA_VISIBLE_DEVICES=0,1

rc=0
"$py" -m torch.distributed.run --standalone --nproc_per_node=2 \
  "$run_dir/run_sft_resume.py" formal --upstream "$upstream" --model "$model" \
  --data "$run_dir/data" --train "$train" --checkpoint "$checkpoint" \
  --config "$run_dir/sft_resume_config.yaml" > "$run_dir/log/formal.log" 2>&1 || rc=$?
printf '%s\n' "$rc" > "$run_dir/log/formal.status"
exit "$rc"
