# 原始 ATPO PPO 只读结果复核（2026-12-03）

## 服务器与版本

14:37–14:38（北京时间），63（amax）SSH 正常响应。I/O 与 memory PSI 的 `full avg60` 均为 0.00%，可用 RAM 约 242 GiB，Swap 已用 4.9 GiB。两张 GPU 利用率为 0%，可用显存 71,632 / 97,237 MiB。唯一 GPU 计算进程是原患者 SGLang（GPU 0 约 25 GiB，HTTP 200）。首次采样有一个 bash 处于 D，复查未见 D；两次 PPO 的 Trainer、Ray worker 和会话均已退出。两次采样间四份 PPO 和 watchdog 日志的大小与 mtime 均未变化。复现分支此前 HEAD 和远端均为 `c9484630549ba4be8300b3c8767106e2aabe6b57`。

## 实际训练阶段

- 指定运行 `rl-rollout-park-20261202` 并非正常完成。两个 Critic rank 均于 12 月 2 日约 17:19:57 返回内部 `critic.update_critic()`，日志 `worker.critic_update_done` 在该调用之后。Trainer 未收到 Critic RPC 回执。17:43:50 触发总时限，退出状态 124。没有 Actor 更新、保存或重载标记。
- 后续诊断 `rl-blocking-offload-20261202` 同样在两个 rank 完成内部 Critic 更新计算后卡住。两个进程都记录 `critic_model_offload_start`，未记录模型卸载完成或优化器卸载开始。这将阻塞定位到 `offload_fsdp_model_to_cpu(self.critic_module)` 调用区间，尚不能区分其内部哪一次复制或同步。23:53:39 触发持续 I/O 保护，退出状态 124。触发时 I/O PSI `full avg10=95.47%`，本次进程树有 35 个 D 状态 PID。
- 两次均未出现新的 OOM 标记。原版 Critic 的 `_optimizer_step()` 会对有限梯度调用 AdamW `step()`，非有限梯度会打印警告并跳过。两个 rank 均完成更新函数，原始 stdout/stderr 未见非有限梯度警告，这是 step 执行的间接证据。没有可核验的 optimizer step counter、权重前后差或写盘权重，因此不能确认 Critic 参数真实变化。Actor PPO 未开始。Trainer 未发布 PPO Loss、KL 或 Gradient Norm，无法判断数值是否正常。

## Checkpoint 和后续 Rollout

从两次 Ray TaskRunner 的实际配置确认 checkpoint 分别写向各运行目录的 `checkpoints/`。两处目录均不存在，未产生 Actor/Critic、optimizer、scheduler 状态或 global-step tracker。没有可重载的 checkpoint，也没有恢复缓存、同步已更新 Actor 权重或下一轮 Rollout 验收。

本轮仅只读核查服务器和既有产物。下一步只针对 Critic 已完成内部更新到 Trainer 收到 RPC 回执之间的 **FSDP 模型 GPU → CPU 卸载**。已验证的 Rollout 释放、Reference 和算法保持现状。
