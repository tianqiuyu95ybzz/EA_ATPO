# Reference log-prob 阻塞复核

2026-12-01 15:30–15:33（北京时间），63（amax）。继续原始 ATPO 单步 RL Smoke。上次定位及历史日志见 [PPO 回传与 I/O 核查](PPO_HANDOFF_IO_AUDIT.md)。复查期间上一轮进程仍在，双卡和主机 I/O 未达到重跑条件。

## 残留、权限与 I/O 读源

旧患者和 PPO 的 tmux 会话均仍在。训练驱动 2127050 的子进程 GCS 2127061 与 raylet 2127759 同属旧实验，WorkerDict 两个 rank 2129367、2129368 及 TaskRunner 2128694、AgentLoop 2130232 均由该 raylet 启动。患者进程 2097430 与 rollout rank 2129922/2129923 属各自原运行。两张 GPU 的计算进程均为已核验的旧实验 PID，本窗口未见其他 GPU 计算任务。GPU 0/1 利用率为 0%，只剩 45,849 / 79,784 MiB。上轮部分停止信号仍显示为待处理 SIGINT，没有再次发送信号或触碰其他任务。

| 当前测量 | 结果 |
| --- | --- |
| 主机 PSI | `full avg60` 95.61–95.63%，`some avg60` 约 99% |
| `/data1` | `/dev/sdb1` ext4，读写挂载，剩 1.9 TiB。三次 2 秒样本读 95.24–96.00 MiB/s，读等待 6.97–7.90 ms，平均队列 12.36–13.71，写入约 0 |
| 根盘、Swap、NVMe | 根盘读 7.03–9.30 MiB/s，队列 0.12–0.20。独立 5.02 秒抽样中 `sda2` 及 `nvme0n1` 读写均近零。Swap 已用约 12.8 GiB |
| 内核等待 | 驱动、GCS、raylet、TaskRunner、AgentLoop、患者 scheduler 及两个 Reference rank 均观察到 D 及 `folio_wait_bit_common`。Reference rank 会在 D 和 futex 等待间变化 |
| 设备状态 | 公开 sysfs 显示 `sdb` 为 `running`，SCSI 错误累计计数 `0x4424` 在 5 秒前后相同。普通账号无权读取内核环形日志和进程内核栈。无法从累计计数判断是否发生本次设备错误 |

独立 5.02 秒内，`sdb` 读 95.01 MiB/s、根盘读 8.76 MiB/s。以下为同期从 `/proc/PID/io` 的 `read_bytes` 差分得到的进程读取，不包含进程内逻辑读取，也没有设备维度。

| PID | 归属 | MiB/s |
| --- | --- | ---: |
| 2127061 | 旧 Ray GCS | 14.52 |
| 2127759 | 旧 raylet | 12.33 |
| 2129367 / 2129368 | 旧 Reference rank | 7.92 / 5.25 |
| 2129922 / 2129923 | 旧 rollout scheduler | 5.16 / 4.01 |
| 2097430 | 旧患者 scheduler | 4.07 |
| 2127050 / 2128694 / 2130232 | 旧驱动、TaskRunner、AgentLoop | 3.43 / 2.14 / 1.74 |

这 10 个已核验的旧实验进程合计约 60.6 MiB/s，采样中约 1,350 个进程的 I/O 对当前账号不可读，不能据此分配 `sdb` 的全部读请求。GCS、raylet 的可执行文件和两个 rank 的 Python、`libffi.so.8.1.4` 都位于 `/data1/tianqiuyu/anaconda3/envs/atpo-cu130`。Reference rank 的 `/proc/PID/maps` 和打开的 FD 未见 `.safetensors`。这证明同一批处于等待的旧进程仍在读盘，未能把具体文件页或每笔读取绑定到 `sdb`，也没有证明是 Reference 权重重读导致停顿。既有 Raylet 证据未见 Spill。

## Reference 精确到达边界

| 环节 | 上轮运行目前可证实的范围 |
| --- | --- |
| 主进程发起 Reference RPC | 已证实。两个旧 WorkerDict 的 Ray 任务标题均为 `ref_compute_ref_log_prob` |
| 两个 rank 收到任务 | 已到达 rank 上的 Ray 任务执行层。旧日志没有进入 FSDP worker 方法体的标记 |
| 模型初始化、CPU 到 GPU、FSDP all-gather | 训练已越过 Worker 初始化。无法确认本次调用的参数搬移或任何 all-gather 的完成情况 |
| Reference forward 和 log-prob | 未确认开始、完成或 Tensor 构造 |
| Rank 返回、Ray Object Store、`ray.get()` | 均未见成功回执。调度器中阻塞的 `ray.get()` 仍是最有证据支持的主进程等待边界 |

固定上游的 FSDP1 初始化对 `role="ref"` 强制使用 `CPUOffload(offload_params=True)`。该配置表示 FSDP 的 CPU 参数驻留和计算时调入。Reference RPC 内没有从 checkpoint 手动加载权重，也没有使用 Actor 路径的 `load_fsdp_model_to_gpu()`。因此即使改 `ref.fsdp_config.param_offload`，也不能假定会关闭上游这个 FSDP1 策略。没有修改驻留设置。

[Reference FSDP 初始化](https://github.com/Quark-Medical/ATPO/blob/25af83688c06917f94245a4db06be7d0924c090c/codes/verl/workers/fsdp_workers.py#L414-L435) · [Reference RPC](https://github.com/Quark-Medical/ATPO/blob/25af83688c06917f94245a4db06be7d0924c090c/codes/verl/workers/fsdp_workers.py#L828-L862) · [Reference micro-batch](https://github.com/Quark-Medical/ATPO/blob/25af83688c06917f94245a4db06be7d0924c090c/codes/verl/workers/actor/dp_actor.py#L301-L360)

## 补丁和验收结果

沿用 `ATPO_PPO_PHASE_TRACE=1` 和同一个 `ppo_phase_trace.patch`。补充 rank 收到 RPC、CPU 批就绪、进入 FSDP 根 wrapper、进入/离开被包裹的模型根模块、log-prob Tensor 的 shape/device 和 rank 开始返回等标记。两个 FSDP 前向标记可区分根 wrapper 和被包裹的模型。嵌套 FSDP 子模块仍可在 forward 内逐层 all-gather，因此根模块标记不能代表全模型通信均已结束。rank 开始返回与驱动收到结果分别记录，具体 Ray 对象落点须结合任务状态核对。

补丁已在本地固定上游上与兼容补丁连续应用，受影响 Python 模块通过编译；开关关闭时不注册 forward hook，开启时三个 hook 按顺序发出元信息，均经本地测试。没有将补丁注入旧进程。

| 项目 | 本轮结果 |
| --- | --- |
| 同两例的 Reference 独立测试 | 未运行。旧进程和资源准入不满足 |
| 原始 PPO 单步与真实 Actor/Critic 更新 | 未运行。无 PPO loss、梯度范数、优化器步数或权重差 |
| RL checkpoint 保存与恢复 | 未运行。无完整 RL checkpoint 可验证 |
| 正式 RL 准入 | 阻塞，先排除主机 I/O 停顿并清理旧进程，再进行两例 Reference 独立回传与真实 PPO 验收 |

## 给 amax 管理员的报障摘要

63（amax）在 2026-12-01 11:34 左右停止输出 PPO 进度，15:30–15:33 仍有多个 Ray/SGLang 进程在 `folio_wait_bit_common`。待处理停止信号多小时未能释放进程。I/O PSI `full avg60` 约 95.6%，`/data1` 的 HDD `/dev/sdb` 持续约 95 MiB/s 读取、队列约 12–14。没有活跃大量 swap 写入，Ray spill 计数为零。请协助核查 `/dev/sdb1` ext4、块层请求等待、设备/控制器日志及典型 PID 2127061、2127759、2129367、2129368 的内核栈或文件页 I/O，确认可安全释放旧进程的方式。登录公告未提供可核验的管理员收件地址，报障待转交。
