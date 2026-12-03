# Critic AdamW 状态串行卸载实测（2026-12-03）

63（amax），基线 `12dd7a09d0517a48c56df4c808d2465a606fd708`，固定原始上游 `25af83688c06917f94245a4db06be7d0924c090c`。本轮只完成一次实际 PPO 尝试。原两例、正式 SFT Actor、FSDP Reference、患者服务和 Rollout 释放配置沿用前次。启动前 I/O 和内存 PSI full 为 0，可用 RAM 约 242 GiB，已用 Swap 约 4.9 GiB，GPU 0/1 分别可用 71,632 / 97,237 MiB。

## 改动与复现

按上一轮补丁链应用 `smoke_serial_critic_offload.patch`，在已有 `ATPO_SMOKE_KEEP_CRITIC_AFTER_STEP=1` 和阻塞式卸载方案上增加 `ATPO_SMOKE_SERIAL_CRITIC_OFFLOAD=1`。两个 rank 通过 CPU Gloo barrier 串行搬运，rank 0 先搬，每次同步复制最多 32 MiB 到 CPU。参数状态和 AdamW 数学保持原格式和逻辑。该开关仅供 Smoke 诊断。

私有配置与日志保留于 `/data1/tianqiuyu/atpo-original-reproduction-20261130/rl-critic-serial-20261203/`。第一次启动检查因患者服务状态文件放错目录而退出，未初始化 GPU 训练。已将标记放到 launcher 预期的 `log/` 后，于 20:52:34 启动实际两例运行。

## 实测

真实 Rollout、Actor old log-prob、FSDP Reference、Value 及 Advantage 已通过。20:59:43 两个 rank 都记录了 Critic 内部更新函数完成，并进入优化器卸载。

| Critic 更新函数返回前 | CUDA 全局可用 MiB | Allocated MiB | Reserved MiB | 阶段 peak allocated MiB |
| --- | ---: | ---: | ---: | ---: |
| rank 0 | 2,054 | 43,325 | 67,616 | 63,698 |
| rank 1 | 21,000 | 43,325 | 74,272 | 63,698 |

rank 0 确实进入搬运，最后一次记录累计搬运 4,134 MiB。rank 1 没有进入搬运回合，两个 rank 均没有完成标记。21:03:41，rank 0 主线程等待 futex，rank 1 主线程处于 D 状态，等待点为 `folio_wait_bit_common`。约 26 秒后也观察到 rank 0 进入同一文件页等待。21:04:13 watchdog 因持续 I/O 压力停止本实验，I/O PSI full avg10 / avg60 为 94.42% / 92.71%，记录本实验进程树 37 个阻塞 PID，运行退出码 124。复查时训练 PID 已退出，GPU 计算进程只剩原患者服务。没有发现新的 CUDA OOM。

Critic RPC 未回传。当前只有内部更新完成日志，缺少可独立验收的优化器步数及权重差。Actor PPO 未进入，Loss/KL 与 Actor 梯度未验收。配置的 checkpoint 目录没有生成步数 checkpoint。保存、重载及 Rollout 恢复尚未验证。

## 判断

两个 rank 同时搬运并非触发故障的必要条件。分块串行搬运依然伴随主机文件页等待与严重 I/O 压力。这些记录未定位具体文件、设备或 Swap 归属，也不足以判定磁盘故障。63 上的正式 RL 暂不具备工程准入条件。下一步先由管理员核对该时间窗内阻塞进程的页等待与各块设备延迟、Swap 及文件系统读路径。若无法恢复健康资源，在独立健康节点复用同一两例配置验证。当前未再启动 GPU 实验。
