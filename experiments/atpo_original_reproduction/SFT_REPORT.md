# Qwen3-8B SFT 工程 Smoke

在原始 VeRL FSDP SFT Trainer 上完成 1 步训练，初始权重为已核验的 Qwen3-8B。使用官方预格式化样本 2 条训练和 2 条同源格式验证。验证输入前缀及目标 token 完全匹配原数据并有有效 loss mask。Launcher 用外部配置完成 Blackwell 适配，使用 FSDP1、CPU offload、BF16 和 SDPA，共两秩，实际全局 batch 2。4 条样本只用于工程测试。

| 指标 | 观测 |
| --- | ---: |
| Step | 1 |
| Train loss | 2.34244 |
| 小样本验证 loss | 1.87445 |
| 双秩梯度范数 | 52.5 |
| AdamW 更新调用 | 两秩各 1 |
| 单步训练用时（不含保存） | 79.34 秒 |
| 模型分片 | 两个，每个 8,190,969,947 字节 |
| 重读状态字典 | 两秩均可反序列化，每份 399 个键 |
| 相对 Base 的抽查变化 | 抽查三份张量合计 10,420,384 个元素变化 |

调度器在优化器后更新。日志中的最后一步学习率为 0，对应单步余弦调度结束。模型分片核查确认权重发生变化。超时退出码 124 出现在写入优化器状态时。该目录缺少稳定的优化器、调度器、数据加载器状态和续训跟踪文件，禁止从它恢复正式训练。保留失败现场，两份模型分片位于受控 `private/sft-smoke/global_step_1`。

全量 4,157 条官方训练记录的 prompt+response token 长度为 487–1,282，大于 1,024 的有 268 条。全部可容纳在 2,048 的候选长度内。已生成全部 4,157 行的受控训练 Parquet，SHA-256 为 `4d0a1398f8d5325c5beed4477c84786429a361a8e042b29857065096e93558ea`。正式训练需要有效全局 batch 128、2 epochs，并提前锁定实际长度、并行、落盘及恢复安排。现有双卡有长驻任务，原版 checkpoint 写入已经触发 360 秒的有界测试时限，因此当前未启动正式 SFT。

## 复现

设置 `UPSTREAM` 为官方独立检出，`MODEL` 为固定 Base，`LAUNCHER` 为本目录，`DATA` 为受控新目录，`CHECKPOINT` 为受控新 checkpoint 路径。

```bash
umask 077
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
args=(--upstream "$UPSTREAM" --model "$MODEL" --data "$DATA" --checkpoint "$CHECKPOINT")
CUDA_VISIBLE_DEVICES='' "$PY" "$LAUNCHER/run_sft_smoke.py" prepare "${args[@]}"
CUDA_VISIBLE_DEVICES=0,1 "$PY" -m torch.distributed.run --standalone --nproc_per_node=2 \
  "$LAUNCHER/run_sft_smoke.py" smoke "${args[@]}"
CUDA_VISIBLE_DEVICES='' "$PY" -m torch.distributed.run --standalone --nproc_per_node=2 \
  "$LAUNCHER/verify_sft_shards.py" "$CHECKPOINT/global_step_1" "$MODEL"
```
