# 正式 SFT 训练

正式候选保留原版 `verl.trainer.fsdp_sft_trainer`、已核验 Qwen3-8B、4,157 条官方记录、已有预格式化边界和 2 epochs。候选长度 2,048 可覆盖已核查的全量长度 487–1,282。作者未公开可唯一恢复的 SFT 优化器超参数。本配置使用发布 Trainer 默认的 AdamW、1e−5、cosine、warmup 比例 0.1，并记录为复现选择。保存频率 8 步也是本地配置。

在两卡、sequence parallel=1 时，原 Trainer 将 `data.train_batch_size=128` 按 DP=2 归一化为每秩 64。若每卡 microbatch=1，每次优化会遍历 64 个 microbatch。原训练 sampler 和 dataloader 都启用 `drop_last`，因此 4,157 行下预计 32 步/epoch，共 64 步。记录有效 batch 128 与每卡 microbatch 1 的区别。

## 本轮正式状态

**正式 SFT 未启动。** 已验证的续训方案使用一个 microbatch 和 FSDP1 CPU offload。原 Trainer 对每个 microbatch 直接 backward，没有在累积时使用 `no_sync()`。PyTorch 明确限制 FSDP1 在 CPU offload 下这样累积，后一次归约会覆盖前一次梯度。源码还显示除以 microbatch 数发生在 backward 之后，日志均值不能作为梯度已平均的证据。现有脚本的正式候选关闭 CPU offload，保留原 Trainer 损失实现，需先在共享资源之外核验多微批梯度语义和显存峰值。复现训练不可直接沿用 Smoke 的 CPU offload 设置。[PyTorch FSDP 限制](https://docs.pytorch.org/docs/stable/fsdp.html) · [锁定的 VeRL Trainer](https://github.com/Quark-Medical/ATPO/blob/25af83688c06917f94245a4db06be7d0924c090c/codes/verl/trainer/fsdp_sft_trainer.py#L444-L490)

完成 Smoke 后以 5 秒间隔独立检查两卡，共各 13 次。GPU 0 平均利用率 6.4%，GPU 1 平均 99.5%，GPU 1 的 13 次均 ≥90%。两张卡各保留原有约 17,154 MiB 进程。当前根分区 SSD 仅余 28 GiB，正式 checkpoint 每份约 49.15 GB，计划另用有容量的受控磁盘。

下一次在适当资源时先比较两个 microbatch 的累积与等价大 batch 的梯度（同时报告上游归一化行为），随后测一个正式 batch 的单步资源上界和 checkpoint 写入时间。若通过，以原 Base 启动正式训练，建立独立正式 checkpoint 路径。最终选定的完整 checkpoint 才导出 HF。工程 Smoke 权重不作为正式 SFT 初始点。
