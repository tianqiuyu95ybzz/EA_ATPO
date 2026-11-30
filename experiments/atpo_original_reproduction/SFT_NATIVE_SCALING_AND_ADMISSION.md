# 原始 ATPO 正式 SFT 梯度口径与资源核查

**正式 2 Epoch SFT 未启动。** amax 两张卡已有计算任务，本轮 2、8、64 microbatch 双卡验收均未启动。完整 checkpoint 所需的可写 SSD 空间也未落实。核查以项目提交 `d64d72d76d13346b0137e2c25eca2cbe1f812790` 为基线。

## 固定使用上游原样梯度口径

amax 的官方独立检出干净，提交为 `25af83688c06917f94245a4db06be7d0924c090c`。Trainer 文件 Git blob 为 `9e65fe6be6a107512d9f05d17c5b820b5291678b`。每个 microbatch 按原版计算的 loss 直接反传。反传后求 microbatch loss 的算术平均值用于日志。完成全部反传后裁剪一次，梯度有限时执行一次 AdamW 更新。原生 scheduler 在正常完成的 training step 末尾推进一次。保留原生 FSDP 同步和梯度缩放，不额外除以累积次数。计划关闭 FSDP1 CPU offload。既有 CPU 探针只覆盖原版循环的调用顺序和梯度口径，真实双卡梯度累积仍待实测。[原版 VeRL Trainer](https://github.com/Quark-Medical/ATPO/blob/25af83688c06917f94245a4db06be7d0924c090c/codes/verl/trainer/fsdp_sft_trainer.py#L436-L513) · [FSDP 限制](https://docs.pytorch.org/docs/stable/fsdp.html#limitations) · [固定配置](sft_accumulation_plan.yaml) · [既有 CPU 探针](SFT_ACCUMULATION_AUDIT.md)

## amax 实测

2026-11-30 16:59:28 至 16:59:48（UTC+08），每 5 秒采样，共 5 轮。两卡各有 80,075 MiB 空闲显存，五轮 GPU 利用率均至少 93%。采样结束后退出，无后台等待任务。

| GPU | 利用率采样 | 空闲显存 |
| --- | --- | ---: |
| 0 | 93%、93%、98%、97%、94% | 80,075 MiB |
| 1 | 99%、99%、94%、93%、99% | 80,075 MiB |

根分区 SSD 可用 28 GiB。既有一个完整断点的 payload 为 49,144,981,065 字节，约 45.77 GiB，尚未计入配置、tokenizer 和 tracker。NVMe 挂载 `/data0` 可用 434 GiB，但当前账号无法写入该挂载根或预期个人路径 `/data0/tianqiuyu`。项目所在的 `/data1` 有 579 GiB 可用，介质为本地 HDD。工程 checkpoint tracker 仍指向 step 2，沿用已有完整续训验证记录。[checkpoint 大小与 SSD 保存实测](SFT_CHECKPOINT_DIAGNOSIS.md) · [续训验收](SFT_RESUME_VALIDATION.md)

## 当前交付边界

双卡各 2、8、64 microbatch 的有效全局 batch 分别是 4、16、128，每卡 microbatch 为 1。三档均未启动，暂无实际更新、优化器步数或显存峰值。资源具备时按顺序验收，每档核对有限 loss、非零梯度、一次裁剪、一次 AdamW 更新、参数变化和双卡显存峰值。全局 batch 128 通过后，从原始 Qwen3-8B 权重使用官方 4,157 条数据训练 2 Epoch，并在受控 SSD 保存全量可恢复断点。正式训练的 Loss、Gradient Norm、最终 HF 权重和 ASK、诊断格式验收目前均未产生。
