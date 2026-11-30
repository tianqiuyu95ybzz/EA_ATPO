# SFT 完整断点续训验证

**完整训练状态验收通过。** 两个 checkpoint 的每秩模型、优化器、extra、数据加载器文件和 step 2 tracker 已独立核对。抽查两份 checkpoint 的三个张量，rank 0 有 1,817,697 个元素变化，rank 1 有 1,837,119 个元素变化。

固定使用未经修改的原版 `FSDPSFTTrainer` 和 Qwen3-8B 预训练权重。官方原格式样本 4 条用于训练，另 2 条仅用于工程验证。两个独立的 `torch.distributed.run` 进程组，均为两秩 NCCL，有效 batch 2，每秩一个 microbatch。调度器从一开始就配置为 2 个优化步。第一进程原生保存 step 1 并在 barrier 后有意结束，第二进程通过原生 `resume_path` 重新构建 Trainer。两段训练均在 SSD 开启原生完整状态保存，未在同一保存过程中导出 HF。

| 检查点 | 结果 |
| --- | --- |
| 第一次真实更新 | step 1，loss 2.34244，梯度范数 52.5，AdamW 使用 LR 1e−5 |
| 第一次完整落盘 | 每秩模型、优化器、scheduler/RNG，两秩齐全。包含数据加载器和原子 tracker |
| 重新初始化后恢复 | 原生读取模型、优化器、调度器、RNG 和数据状态。全局 step=1，调度器索引=1，下一次更新 LR=5e−6 |
| AdamW 连续性 | 两秩各 37 个 optimizer slot，恢复时 step=1，抽查 `exp_avg` 指纹与保存一致 |
| RNG 与数据连续性 | 两秩 CPU、CUDA、Python 和 NumPy RNG 与 step 1 保存值一致。两秩均取到各自预期的第二批 |
| 第二次真实更新 | step 2，loss 1.88179，梯度范数 25.5，LR 5e−6。两秩 optimizer step=2，动量指纹变化。下一步 LR 为 0，符合两步 cosine 调度 |

step 2 也原生写完完整文件，原子 tracker 已指向 2。恢复进程的 750 秒外层时限在最后日志和 checkpoint 完成之后触发（退出码 124）。此处的训练状态验收依据完整文件、原生恢复及更新证据，退出流程仍有待缩短。

恢复初期在原始 Base 机械盘 mmap 读入处观察到 I/O 等待。用低优先级顺序读取原模型充实页缓存后继续同一次 resume，模型与训练状态路径保持不变。

## 复现

使用已审计环境。变量 `UPSTREAM` 指向原版 ATPO 检出，`MODEL` 指向锁定的 Base，`DATA`、`SSD_CKPT`、`LOG` 和 `EXP` 分别指向受控数据目录、空的本机 SSD checkpoint 目录、日志目录及本实验。两个完整 checkpoint 共约 98.3 GB，需要预留系统空间。

```bash
umask 077
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NCCL_RAS_ENABLE=0
set -e
args=(--upstream "$UPSTREAM" --model "$MODEL" --data "$DATA"
      --checkpoint "$SSD_CKPT" --config "$EXP/sft_resume_config.yaml")
CUDA_VISIBLE_DEVICES='' "$PY" "$EXP/run_sft_resume.py" prepare "${args[@]}"
for phase in save resume; do
  rc=0
  CUDA_VISIBLE_DEVICES=0,1 timeout 750 "$PY" -m torch.distributed.run --standalone \
    --nproc_per_node=2 "$EXP/run_sft_resume.py" "$phase" "${args[@]}" \
    > "$LOG/$phase.log" 2>&1 || rc=$?
  printf '%s\n' "$rc" > "$LOG/$phase.status"
  test "$rc" -eq 0 || { test "$phase" = resume && test "$rc" -eq 124; }
done
"$PY" "$EXP/verify_resume_receipts.py" "$SSD_CKPT" "$LOG"
CUDA_VISIBLE_DEVICES='' "$PY" "$EXP/verify_sft_step_delta.py" "$SSD_CKPT"
```
