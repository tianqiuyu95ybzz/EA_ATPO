# 下一阶段 RL 准入

优先完成同一份正式 SFT Actor 的一次受控 PPO 更新。已有真实患者交互和原版树搜索结果可作为前置证据。

1. 等旧进程退出、主机 I/O 恢复稳定、两张卡空出安全资源后，用同一两例重跑。开启阶段标记，重点确认两个 Reference rank 的前向和 Ray 回传。若已取得容量足够的可写 NVMe，优先用于新运行目录。14:52 检查时 `/data0` 尚无写权限。[PPO 回传与 I/O 核查](PPO_HANDOFF_IO_AUDIT.md)
2. 在同一次 Smoke 中核对原版 Reward、Actor/Critic optimizer step 和真实参数差；保存受控 RL checkpoint，并在新进程中用原版加载入口确认 global step、AdamW、scheduler 和 DataLoader 连续性。
3. 单步成功后再恢复正式 RL 的发布 warmup、搜索预算和训练规模。正式配置还需要验证原生多步 Rollout 权重同步、两张卡的持续显存余量、共享磁盘吞吐和评测端点。

当前双卡支持已验证到真实 Rollout；持续 PPO 和 checkpoint 恢复仍是正式启动条件。
