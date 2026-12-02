# 2026-12-02 Critic 更新与卸载复核

服务器 63（amax），实验分支起点实查为 `2487b1177b0799901abefdaf05d7cbf199d24c3f`，固定上游版本 `25af83688c06917f94245a4db06be7d0924c090c`。原两例、正式 SFT、已验证的 Reference 及 PPO/ATPO 算法保持不变。患者服务 PID 2146531 没有重启。

## 补齐上一轮证据

SSH 恢复后在 `rl-rollout-park-20261202` 的 Ray worker stdout 找到两个 rank 的 `critic_update_done`。同时暂卸 Rollout 权重和 KV 后，Critic 更新计算完成，未再出现 AdamW OOM。Trainer 未收到 Critic RPC 返回，17:43:50 由 30 分钟 watchdog 停止（退出码 124），没有 checkpoint，也没有进入 Actor 更新。[上一轮阶段显存报告](ROLLOUT_MEMORY_20261202.md)

复查时患者服务占约 25.0 GiB，GPU 0/1 可用 71,632 / 97,237 MiB，I/O 和内存 PSI 接近零。以前的更新 OOM 分布包括 GPU 0 的患者服务、约 11.83 GiB 的 Rollout 子进程、约 57.61 GiB 的合并训练 Worker，无法用 nvidia-smi 单独拆分梯度或优化器变量。Rollout 使用 eager，禁用 CUDA Graph 和 piecewise CUDA Graph，旧 KV 容量 41,825 token、约 2.88 GiB/卡。KV-only 释放所得 3,320 MiB/卡已实测，仍有 Critic OOM。权重加 KV 释放所得约 11 GiB/卡已两次实测，可区别于训练进程 PyTorch reserved。

## 本轮实测

23:44:43 启动 `rl-blocking-offload-20261202`。沿用已实测的 Rollout 权重加 KV 暂卸和原 Reference 的阶段释放。仅在单步 Smoke 开关下将 Actor/Critic 更新后的 VeRL CPU 卸载复制改为阻塞，并分别记录模型和优化器边界，优化器数学、更新频率及 checkpoint 格式保持原实现。配置 `ATPO_SMOKE_BLOCKING_OFFLOAD=1` 传给 Ray worker。关闭开关时保留原默认异步传输。

| 阶段 | rank | CUDA 全局可用 MiB | PyTorch allocated MiB | reserved MiB | 阶段 peak allocated MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rollout 权重加 KV 释放前 | 0 | 40,474 | 16,818 | 18,088 | 40,741 |
| Rollout 权重加 KV 释放后 | 0 | 51,638 | 16,818 | 18,088 | 40,741 |
| Rollout 权重加 KV 释放前 | 1 | 66,776 | 16,818 | 17,390 | 40,741 |
| Rollout 权重加 KV 释放后 | 1 | 77,940 | 16,818 | 17,390 | 40,741 |
| Critic 更新计算完成 | 0 | 3,242 | 43,325 | 66,428 | 63,698 |
| Critic 更新计算完成 | 1 | 20,968 | 43,325 | 74,304 | 63,698 |

Rollout 批拼接后才释放；两卡全局分别多 11,164 MiB，训练 Worker 的 reserved 不变。更新期没有额外 rollout 请求。23:51:31 同一两例的真实 Reference、value、Advantage 完成并进入 Critic 更新。23:51:40.38 两个 rank 的 `critic.update_critic` 都正常返回；随后进入 `offload_fsdp_model_to_cpu(self.critic_module)`，一直没有模型卸载完成或优化器卸载入口。Trainer 没有收到 Critic 更新 RPC，因此没有发布完整 optimizer step、gradient norm 或损失汇总；没有 checkpoint 可用于独立核对权重差。该证据可确认 Critic 更新计算已跨过先前 OOM，不能替代完整 PPO 验收。

23:52:57，两个 rank 和 Trainer 均为 D，`wchan=folio_wait_bit_common`，I/O PSI `full avg10=95.46%`。23:53:21 左右四秒内 major page faults 增 5,750，swap-in 3 页、swap-out 0，两个 rank 分别新增约 35.8 / 34.7 MiB 的进程读取，写入增量为零。同期 `/data1` 磁盘读取约 95 MiB/s，读等待约 8.2–8.9 ms，平均队列约 14；根盘读约 33–36 MiB/s。进程 I/O 计数不能定位具体文件。没有到达 optimizer CPU offload，不能把卡点归因到 optimizer CPU 传输。

23:53:39 持续 I/O 保护触发，`full avg10=95.47%`，记录 35 个本次进程树中的阻塞 PID。独立运行结束码 124。23:54:25 确认三个目标 PID 已退出、无 PPO tmux、原患者服务 HTTP 200、checkpoint 目录未创建。未再启动新实验。

## 验收结论

- Critic OOM 已通过 Rollout 权重和 KV 阶段释放绕过。Critic 两个 rank 均已完成更新计算。
- CPU 模型卸载阻塞可复现，阻塞式复制未解除，尚未进入 Actor 更新。
- Actor/Critic 权重差与 optimizer step 未通过 checkpoint 独立验证。RL checkpoint 保存及重载、Rollout 恢复和更新后的权重同步未执行，正式 RL 未准入。
- 受控日志保存在 `/data1/tianqiuyu/atpo-original-reproduction-20261130/rl-blocking-offload-20261202/log/`，Ray rank 日志位于 `/tmp/atpo-closure.f3tzt9lc/ray/session_latest/logs/`。一并保留实际 Hydra 启动配置。Git 仅包含非敏感补丁、启动配置和统计报告。
