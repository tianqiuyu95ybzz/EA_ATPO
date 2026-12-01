# 下一阶段 RL 准入

优先完成同一份正式 SFT Actor 的一次受控 PPO 更新。已有真实患者交互和原版树搜索结果可作为前置证据。

1. 在主机 I/O 恢复稳定的时间窗口，用同一两例配置验证 Ray 在已完成树搜索之后能正常交回批次。记录 Agent Loop 后处理、Ray 回传、Reward 接收和 Actor 旧 log-prob 四处阶段边界。优先将正式 Actor 权重缓存于可写本机 SSD，并在兼容的独立算力或端点安排患者服务，降低两个 Rollout 环境共同占用。
2. 在同一次 Smoke 中核对原版 Reward、Actor/Critic optimizer step 和真实参数差；保存受控 RL checkpoint，并在新进程中用原版加载入口确认 global step、AdamW、scheduler 和 DataLoader 连续性。
3. 单步成功后再恢复正式 RL 的发布 warmup、搜索预算和训练规模。正式配置还需要验证原生多步 Rollout 权重同步、两张卡的持续显存余量、共享磁盘吞吐和评测端点。

当前双卡支持已验证到真实 Rollout；持续 PPO 和 checkpoint 恢复仍是正式启动条件。
