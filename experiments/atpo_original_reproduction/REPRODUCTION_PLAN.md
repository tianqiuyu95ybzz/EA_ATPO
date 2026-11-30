# 原始 ATPO 复现状态

截至本轮，已完成资产审计、Blackwell SFT 环境适配、一次真实 SFT 优化以及官方 RL 数据转换。完整原始 ATPO 复现未通过。正式 SFT、患者服务、RL 更新和同协议评测仍待执行。新 V3 策略和 Router 实验暂停。

| 阶段 | 状态 | 后续准入 |
| --- | --- | --- |
| A 资产与版本 | 已核查 | 固定上游和数据指纹 |
| B 环境 | SFT Trainer 实测可运行，RL 入口可导入 | 完成患者服务及 rollout 运行兼容性 |
| C SFT | 一步更新完成，完整续训保存超时 | 安全资源窗口内验证完整 checkpoint 保存及恢复，再做 2 epochs |
| D–E RL | 官方训练 Parquet 已准备 | 正式 SFT checkpoint、患者 API 和足够的隔离资源 |
| F 评测 | 未执行 | 同模型血统、官方测试任务与相同模拟器协议 |

下一项具体任务是在可安排的 GPU 与写入窗口内完成含 optimizer、调度器、数据加载器和续训指针的正式 smoke checkpoint 保存及恢复。HF 权重导出单独执行，可以独立测量 checkpoint 资源开销。之后核对作者批量语义，按有效全局 batch 128 和 2 epochs 配置正式 SFT。
