# Critic 参数驻留实测（2026-12-03）

服务器 63（amax），基线 `83d922815be0bc9aea9346957b738f5a12fdb75a`，固定原始上游 `25af83688c06917f94245a4db06be7d0924c090c`。启动前无残留 PPO，I/O 和内存 PSI 均为 0%，可用 RAM 242 GiB，Swap 已用 4.9 GiB。GPU 0/1 可用 71,632 / 97,237 MiB，仅 GPU 0 运行原患者服务，HTTP 200。两次均复用已验证的正式 SFT、原两例、Reference 和 Rollout 阶段释放，未改 AdamW 或 PPO 算法。

## 原生配置与运行结果

固定版 Critic Worker 分别读取 `critic.model.fsdp_config.param_offload` 和 `optimizer_offload`。模型迁移、AdamW 状态迁移分别由对应开关控制。按 8B 级 FP32 两卡分片估算，Critic 参数常驻约 15.3 GiB/卡。若与 Actor FP32 参数及两套 AdamW moment 重叠（这里只计 Actor 的 moment），仅这些分片约需 61 GiB/卡，GPU 0 在患者进程以外约剩 70 GiB，未计梯度、activation、unshard 和 CUDA 运行时，不能预判 Actor 会安全通过。

| 运行 | 结果 |
| --- | --- |
| `rl-critic-resident-20261203` | 原生配置 `param_offload=false, optimizer_offload=true`。Reference 模型已就绪，Rollout 初始化时报 `Not enough memory. Please try to increase --mem-fraction-static.`，退出码 1。未改 Rollout KV 配置，未进入更新 |
| `rl-critic-keep-after-20261203` | 恢复默认 Critic 启动配置；加入一次性 Smoke 开关，仅在 Critic 更新函数返回之后将其模型保留于 GPU，继续原阻塞式 optimizer offload。两 rank 跨过旧模型卸载卡点，随后均停在 optimizer GPU → CPU 卸载，Critic RPC 未返回 |

17:21:35，两个 rank 均记录 `critic_update_done`、`critic_model_kept` 和 `critic_optimizer_offload_start`，未记录优化器卸载完成。

| Critic 更新计算完成 | CUDA 全局可用 MiB | PyTorch allocated MiB | reserved MiB | 阶段 peak allocated MiB |
| --- | ---: | ---: | ---: | ---: |
| rank 0 | 3,240 | 43,325 | 66,428 | 63,698 |
| rank 1 | 20,966 | 43,325 | 74,304 | 63,698 |

17:22:32 Trainer 与双 rank 均 D，`wchan=folio_wait_bit_common`。17:23:03 前后的 4 秒样本，major faults 增 19,932、swap-in 1,031 页、swap-out 204 页，两 rank 分别读约 132 / 129 MiB、写入增量为零。同期 `/data1` 读约 95 MiB/s，根盘读约 90–94 MiB/s。进程计数没有设备或文件归因。17:23:30 watchdog 在 I/O PSI `full avg10=93.84%` 时触发（36 个本次进程树阻塞 PID），退出码 124。17:27:23 确认训练进程退出，只剩原患者服务且 HTTP 200，无 checkpoint。没有继续尝试。

## 验收

Critic RPC 未返。双 rank 内部更新完成，缺少可独立核验的 optimizer step、参数前后差与有效 Loss/KL/梯度指标。Actor 未进入 PPO 更新，没有 Actor 峰值。未保存或重载 checkpoint，Rollout 恢复与 Actor 权重同步未执行。正式 RL 未准入。阶段保留绕过了模型卸载，故障转移到优化器状态传输，并伴随系统文件页等待。后续 GPU 尝试需要先处理主机存储/换页阻塞或使用健康节点。

两次运行的私有原始日志、实际配置和 watchdog 状态保留于各自的 `/data1/tianqiuyu/atpo-original-reproduction-20261130/rl-critic-*-20261203/log/`。可复现的阶段保留方案为在上一轮补丁链后应用 `smoke_keep_critic_after_step.patch`，从原 Critic 启动配置启用 `ATPO_SMOKE_KEEP_CRITIC_AFTER_STEP=1`，仅用于已固定为一步的 launcher。关闭开关时保留原默认行为。
