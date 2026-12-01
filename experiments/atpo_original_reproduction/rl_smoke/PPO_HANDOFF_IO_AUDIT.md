# 原始 ATPO PPO 回传与主机 I/O 核查

2026-12-01，63（amax），北京时间。报告分支以 `9d6cda745ee02bd8f699cc98e0334f1971d33785` 为起点。原始代码固定在 `25af83688c06917f94245a4db06be7d0924c090c`。现场仍处于高 I/O 等待，本轮只核查旧运行并准备可选诊断补丁。

## 旧进程与 GPU

14:52–14:54，`atpo-patient-20261201` 和 `atpo-ppo-smoke-20261201` 两个旧 tmux 会话仍在。按运行时间、UID、父进程和进程标题核对。状态会随采样变化，以下为已观察到的状态。

| PID | 作用 | 等待或占用 |
| --- | --- | --- |
| 2097430 | 患者 SGLang scheduler | D，`folio_wait_bit_common`，GPU 0 上 25,596 MiB |
| 2128694 | Ray `TaskRunner.run` | D，`folio_wait_bit_common` |
| 2129367 / 2129368 | 双 rank Reference WorkerDict | 分别观测到 futex 等待和 D，两进程标题均为 `ray::WorkerDict.ref_compute_ref_log_prob` |
| 2129922 / 2129923 | SGLang TP=2 rollout scheduler | 每 rank 15,272 MiB。一度观测到 futex 等待和 D |
| 2130232 | Ray AgentLoopWorker | D，`folio_wait_bit_common` |

GPU 0/1 分别剩 45,849 / 79,784 MiB，利用率均为 0%，计算进程均属上轮实验。部分 PID 的 `ShdPnd` 已有 SIGINT。没有再次发送停止信号，也没有操作其他任务。`/proc/PID/stack` 和 `/proc/PID/syscall` 受权限限制，未取得内核栈和当前系统调用。没有捕获可证实 NCCL 同步挂起的回执。

## 压力实测

- `/proc/pressure/io` 的 `some avg60` 为 99.00%，`full avg60` 为 95.21–95.52%。`Dirty` 约 552 KiB，`Writeback` 为 0 KiB（单次快照）。
- `iostat -dxmy sda sda2 sda3 sdb nvme0n1 2 4` 中，`/data1` 所在机械盘 `sdb` 读取约 94–95 MiB/s，平均读取等待 6.64–7.50 ms，平均队列 11.88–13.54。该设备在此时段写入近零，`%util` 约 24–27%。`/tmp`、`/var/tmp` 所在根盘分区 `sda3` 读取约 6–12 MiB/s，平均读取等待低于 1 ms。`/data0` 所在 NVMe 在所采窗口接近空闲。
- `/data1` 剩 1.9 TiB、inode 使用 3%；根分区剩 47 GiB、inode 使用 7%；`/data0` 剩 434 GiB、inode 使用 1%；`/dev/shm` 容量 126 GiB、使用 289 MiB。当前账户无 `/data0` 写权限，`/data0/tianqiuyu` 不存在。原 RL checkpoint 配置在 `/data1` 受控目录。
- Swap 位于 `sda2`，已用约 12.8 GiB。相隔约 3 秒的 `vmstat` 计数增量为 swap-in 22 页、swap-out 0 页、major faults 3,814。该采样更符合读等待，未见活跃的大量 swap 写入。
- 进程累计读写也明显偏向读取。两个 Reference rank 累计 `read_bytes` 约 121/115 GiB、`write_bytes` 约 176/160 KiB，RSS 约 19.6/17.7 GiB，`VmSwap` 约 1.5/4.7 GiB。累计值覆盖模型加载等更早阶段。进程 maps 中多处文件映射落在 `/data1`，这些映射无法定位这次等待的具体文件。
- 固定旧 Ray session `/tmp/ray/session_2026-12-01_11-26-58_945317_2127050` 的对象池配置为 3 GiB。可见 Raylet dump 中当前 spill 字节数及回调队列为零，未找到 spill 目录或对象 spill/restore 事件。进程未生成 RL checkpoint。没有证据支持通过加大对象池、迁日志或继续调整 Offload 来解决这次阻塞。

**判断**：`/data1` 承担了当前采样中的主要设备读取和队列压力，多进程处于文件页 I/O 等待。原始故障的具体文件、读请求发起者以及当前 Ref 内部函数尚未锁定。`/data1` 读拥塞是已有证据支持的资源瓶颈，监测没有证明磁盘故障、Ray spill 或 checkpoint 写入导致此次停顿。

## 树搜索与 PPO 的最后可见阶段

1. 旧 AgentLoop 日志有两个 `Search Complete`，分别产出 2 和 3 条终止轨迹。该日志位于 `UserAssistantAgentLoop.run()` 的轨迹转换之前。
2. 两个同一运行的 WorkerDict 均处在 `ref_compute_ref_log_prob` 进程标题。官方代码中，训练批次只有在 `AgentLoopManager.generate_sequences()` 回到 `RayPPOTrainer.fit()`、完成 repeat/union/pad、走过 reward 计算或提交以及 Actor old-log-prob 回传后，才会调 `ref_policy_wg.compute_ref_log_prob(batch)`。因此此次证据可把进度收窄到 **PPO 已构造训练批并发出 Reference log-prob 调用**。没有可靠证据表明 Reference RPC 返回、异步 Reward 被接收或 Advantage 已就绪。
3. `WorkerGroup` 默认阻塞派发，`func_generator()` 内部通过 `ray.get(output)` 收集 Ref Worker 返回。结合两个 rank 的标题和 D 状态，这是最可能的程序等待边界。Ray 状态 API 未返回可用任务明细，内核栈不可读，未能在 Ref 内进一步区分 CPU/GPU 数据搬移、FSDP 前向/重分片或 RPC 返回。
4. 旧合并日志 `log/ppo.log.tmp` 最后修改时间为 11:34:13，没有 Advantage、Actor/Critic 更新或 PPO loss 回执。未发现可恢复的 RL checkpoint。没有再次执行 PPO。

上游位置：[树结束和转换](https://github.com/Quark-Medical/ATPO/blob/25af83688c06917f94245a4db06be7d0924c090c/codes/recipe/atpo/user_assistant_agent_loop.py#L578-L590) · [AgentLoop 汇集](https://github.com/Quark-Medical/ATPO/blob/25af83688c06917f94245a4db06be7d0924c090c/codes/recipe/atpo/agent_loop.py#L889-L925) · [训练端 Reward、Ref 与更新](https://github.com/Quark-Medical/ATPO/blob/25af83688c06917f94245a4db06be7d0924c090c/codes/recipe/atpo/mt_trainer.py#L1185-L1359) · [Ray 阻塞收集](https://github.com/Quark-Medical/ATPO/blob/25af83688c06917f94245a4db06be7d0924c090c/codes/verl/single_controller/ray/base.py#L41-L49)。

## 最小诊断改动与复现

`ppo_phase_trace.patch` 在隔离 worktree 的轨迹转换、Ray 汇集、训练批、Reward、Reference 前向、Advantage、Actor/Critic 更新与 checkpoint 边界写入 opt-in 标记。日志字段限时间、PID、阶段、计数和 tensor shape 等元信息。补丁保持训练公式、调度和现有配置。已在本地依次应用兼容补丁和诊断补丁，编译受影响模块并验证日志开关。未在旧进程注入补丁或执行资源迁移。

上一轮日志、数据及 SFT 权重仍保留。待旧进程完全退出、I/O PSI 恢复且双卡安全可用，再用新受控运行目录复跑既有两例 Smoke。优先取得可写 NVMe 位置用于运行资产和 checkpoint，并先核验容量。当前不足以启动正式训练。

可用只读复核入口包括 `cat /proc/pressure/io`、`iostat -dxmy sda sda2 sda3 sdb nvme0n1 2 4`、`df -hT`、`df -i`、`ps -p <verified-pids> -o pid,stat,wchan,comm`、`/proc/PID/status`、`/proc/PID/io` 及旧会话的 Raylet dump。只保留元信息，患者原始对话和模型状态留在 63。
