# 原版 ATPO 阶段索引

| 交付 | 内容 |
| --- | --- |
| [状态与执行顺序](REPRODUCTION_PLAN.md) | 正式复现的阶段及阻塞 |
| [官方配置和资产](OFFICIAL_CONFIG_AUDIT.md) | 官方数据指纹、历史 checkpoint 血统和论文差异 |
| [环境](ENVIRONMENT.md) | Blackwell 与依赖实际测试 |
| [SFT 运行](SFT_REPORT.md) | 一步优化、checkpoint 边界及复现命令 |
| [RL 运行](RL_REPORT.md) | 官方 Parquet 的转换结果与正式 RL 前提 |
| [ASK 评测](ASK_EVALUATION.md) | 同协议评测状态 |
| [论文对照](PAPER_COMPARISON.md) | Qwen3-8B 论文参考 |
| [完整 checkpoint 诊断](SFT_CHECKPOINT_DIAGNOSIS.md) | 两秩原生保存时长及内存 |
| [续训验证](SFT_RESUME_VALIDATION.md) | 分离进程的 step 1 → step 2 |
| [正式 SFT 状态](SFT_TRAINING_REPORT.md) | 全局 batch 128 与梯度累积准入 |
| [双卡 RL 可行性](RL_2GPU_FEASIBILITY.md) | 原生配置预览与资源条件 |
| [环境和 checkpoint 清单](SFT_ENVIRONMENT_CHECKPOINTS.md) | 版本及受控保存位置 |
| [多 microbatch 梯度审计](SFT_ACCUMULATION_AUDIT.md) | 原 Trainer CPU 对照及 GPU 阻塞 |
| [正式训练准入](SFT_ACCUMULATION_ADMISSION.md) | 当前 GPU、存储与 RL 后续阶段 |
| [原版梯度口径与本轮资源核查](SFT_NATIVE_SCALING_AND_ADMISSION.md) | 固定原生梯度口径，双卡及 SSD 暂不满足正式 SFT 条件 |
| [双卡累积验收](SFT_DUAL_GPU_ACCEPTANCE.md) | 双卡验收、正式 2 Epoch 训练、完整断点、HF 导出和格式检查均完成 |
| [原版 RL Phase D/E Smoke](rl_smoke/README.md) | 患者、TP=2 及原版树搜索已实测，PPO 完成和恢复待验证 |
