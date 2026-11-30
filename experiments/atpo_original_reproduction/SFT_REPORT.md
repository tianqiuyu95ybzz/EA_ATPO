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

## 模型权重恢复

从两份已完成的模型分片重新建立官方 merger 所需的输入目录。只复制原 Base 的模型和 tokenizer 配置，训练权重取自 Smoke 分片。使用官方 `verl.model_merger` 获得受控 `private/sft-smoke-hf`（`model.safetensors` 为 16,381,517,208 字节）。Transformers 5 的视觉 AutoModel 类名变化通过进程内兼容别名处理，Qwen3 的因果语言模型分支保持原样。GPU 试读加载完 399 个权重后，前向验证在共享负载下超时。CPU 上重新完整载入并取得有限的前向 logits，形状为 `(1, 3, 151936)`，另一次 CPU 贪心解码生成了 4 个新 token。此导出只用于模型推理验证，不含可续训状态。

```bash
# MERGE_INPUT and MERGED_MODEL are fresh controlled paths outside the checkout.
mkdir -m 700 "$MERGE_INPUT" "$MERGE_INPUT/huggingface"
ln -s "$CHECKPOINT/global_step_1/"model_world_size_2_rank_{0,1}.pt "$MERGE_INPUT/"
cp "$MODEL"/{config.json,tokenizer.json,tokenizer_config.json,generation_config.json} \
  "$MERGE_INPUT/huggingface/"
printf '%s\n' '{"FSDP_version":1,"world_size":2}' > "$MERGE_INPUT/fsdp_config.json"
cd "$UPSTREAM/codes"
CUDA_VISIBLE_DEVICES='' "$PY" -c \
  'import runpy,transformers; transformers.AutoModelForVision2Seq=transformers.AutoModelForImageTextToText; runpy.run_module("verl.model_merger",run_name="__main__")' \
  merge --backend fsdp --local_dir "$MERGE_INPUT" --target_dir "$MERGED_MODEL"
```
