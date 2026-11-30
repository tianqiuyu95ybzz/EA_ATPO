# 原始 ATPO 双卡梯度累积验收

2026-12-01，在 amax 两张 RTX PRO 6000 Blackwell 上跑通 2、8、64 microbatch 三档。启动前连续 20 次采样均为 0% 利用率，每卡最少 97,237 MiB 空闲。每档从原始 Qwen3-8B 初始化，使用原版 VeRL FSDP1 SFT Trainer，每卡 microbatch 为 1，关闭参数与 CPU offload。探针只执行一次实际训练更新，以 1e-5 的非零初始学习率核对参数变化。正式训练按锁定配置使用原版 scheduler 及 warmup。

| 每卡 microbatch | 全局 Batch | Loss | 裁剪前梯度范数 | 峰值分配 MiB（rank 0 / 1） | 峰值保留 MiB（rank 0 / 1） | 抽查变化的参数元素（rank 0 / 1） |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 4 | 2.059374 | 109 | 39,077 / 39,077 | 48,266 / 49,018 | 4,683 / 5,205 |
| 8 | 16 | 2.173828 | 366 | 39,078 / 39,078 | 48,266 / 49,018 | 4,714 / 5,182 |
| 64 | 128 | 2.188643 | 3,008 | 39,081 / 39,081 | 48,270 / 49,022 | 4,672 / 5,161 |

每档两个 rank 均观察到一次梯度裁剪、一次 AdamW 更新和一次学习率调度。64 档的两秩 optimizer slot 都进入 step 1。每卡每次反传后分配显存均为 15,644 MiB。三档从固定训练数据读取不同数目的样本，Loss 和梯度范数仅用于验收。[原版梯度口径](SFT_NATIVE_SCALING_AND_ADMISSION.md) · [实际启动配置](sft_resume_config.yaml)

## 正式训练

正式训练使用官方 4,157 条 SFT 数据、全局 Batch 128、序列长度 2,048、原始 Base、FSDP1 和 2 Epoch。原生 DataLoader 的 `drop_last` 每轮预计产生 32 个优化步。每 8 步保存模型、AdamW、scheduler/RNG 和数据加载器的完整断点，原生轮换保留两份。

正式 SFT 于 2026-12-01 02:37（UTC+08）从原始 Qwen3-8B 启动。第 64 步完整续训指针于 05:12:57 更新，训练退出码为 0。共完成两轮和 64 个优化器步。第一步按原版 warmup 使用 LR 0，第 2 步开始使用非零 LR。第一步训练 loss 为 2.188643，第 32 步为 1.008395，第 64 步为 0.938642。第 64 步裁剪前梯度范数为 103，两个工程验证样本的最终 loss 为 1.031542。原 Trainer 记录的训练步耗时合计 8,402.42 秒。两秩正式训练最大分配显存为 42,547 MiB，最大保留显存为 49,150 MiB。[64 步非敏感指标](formal_training_metrics.csv) · [正式启动脚本](launch_formal_sft.sh)

## 断点和 HF 导出

`/data0/tianqiuyu` 当时不可写。旧工程 step 2 的 13 个文件逐项完成 SHA-256 校验并归档至项目 HDD，保留了原续训入口和 tracker。根 SSD 开跑前可用 138 GiB。本次写完 8 个周期断点，每次用时约 110–121 秒。原生轮换最终保留 `global_step_56` 和 `global_step_64`。第 64 步模型、AdamW、extra 和 DataLoader 文件共 49,144,983,177 字节，逐文件核对了 ZIP 目录及必要的配置。两秩的 extra 状态均可读取，scheduler 的 last_epoch 为 64，CPU、CUDA、Python 和 NumPy RNG 字段齐全。

服务端总项目目录为 `/data1/tianqiuyu/atpo-original-reproduction-20261130`。

| 产物 | amax 路径 |
| --- | --- |
| 最终完整训练状态 | `/var/tmp/atpo-sft-formal.mzVNyyN7/global_step_64` |
| Hugging Face 模型 | 项目目录下 `private/atpo-sft-formal-hf-20261201` |
| 完整训练和导出日志 | 项目目录下 `sft-gpu-admission-followup-20261130/log` |
| 实际解析后的配置 | 项目目录下 `sft-gpu-admission-followup-20261130/data/resolved_formal.yaml` |

使用原版 VeRL FSDP merger 在 CPU 上合并两份模型分片。导出的 `model.safetensors` 为 16,381,517,208 字节，SHA-256 为 `f04c0d0cde43865cafcd9cf490b63dd833832ab5ac38ff1ebbbcba39987dcdb3`。对比 Base 和最终 HF 文件中三个固定的 16×64 权重切片，3,072 个抽查元素中有 336 个发生变化。随后在 GPU 0 以 BF16 和 Eval 模式重新加载 HF 权重。用 6 条固定的官方 SFT 训练格式前缀做贪心解码，6 条均符合动作格式，其中 `Question:` 2 条，`Final Answer:` 4 条，动作类别与训练记录一致 5/6。该检查覆盖导出、加载和输出格式。完整输入与生成留在 amax 受控目录。[格式检查代码](verify_formal_sft_hf.py)

导出命令在官方检出的 `codes/` 目录运行。下面两个路径分别指向最终工程断点和独立 HF 输出。

```bash
CUDA_VISIBLE_DEVICES='' "$PY" -c \
  'import runpy,transformers; transformers.AutoModelForVision2Seq=transformers.AutoModelForImageTextToText; runpy.run_module("verl.model_merger",run_name="__main__")' \
  merge --backend fsdp --local_dir "$FINAL_CHECKPOINT" --target_dir "$HF_MODEL"
```
