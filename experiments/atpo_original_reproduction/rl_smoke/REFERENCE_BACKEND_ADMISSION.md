# Reference 后端与 PPO 准入复查

2026-12-01 23:15–23:16（北京时间）。基线提交 `178e335bb008369a64f6af99c0a35df9b43aa1bc`。本轮没有启动 GPU 测试、停止旧进程、迁移数据或修改原始训练算法。

## 63（amax）

| 指标 | 实测 |
| --- | --- |
| 旧运行 | `atpo-ppo-restart-20261201` 和患者服务仍在。Ray GCS 2148123、raylet 2148822、TaskRunner 2149753、Reference rank 2150457/2150458 均观察到 D，`wchan=folio_wait_bit_common` |
| Reference | 两个 rank 的最后阶段仍为 20:27:14 的 `reference_worker.fsdp_forward.enter`。没有模型 forward 入口或 Reference 回传 |
| GPU | 两张 RTX PRO 6000 利用率均为 0%，已用显存 50,010 / 24,409 MiB，可用 47,241 / 72,842 MiB。可见计算进程仍属运行中的患者模型、Reference 与 SGLang TP=2 |
| 主机压力 | I/O PSI `full avg60=93.98%`；内存 PSI `full avg60=9.76%`；CPU PSI `some avg60=0.00%` |
| RAM 与 Swap | `MemAvailable` 约 95.7 GiB，Shmem 约 106.8 GiB；Swap 已用约 12.8 GiB，两个 Reference rank 的 `VmSwap` 约 4.0 / 4.7 GiB |
| 短窗读取 | 5 秒内 rank 0/1 的 `read_bytes` 分别新增约 122.3 / 116.6 MiB，写入增量为零。同期系统 major faults 增加 9,676，swap-in 6 页、swap-out 10 页 |
| 设备 | `sdb`（`/data1`）持续读约 95 MiB/s，读等待 6.66–6.69 ms，平均队列约 11.5；根盘 `sda` 约 104 MiB/s，空闲的 `/data0` NVMe 当次未见吞吐 |
| 容量 | `/data1` 剩约 1.9 TiB，根分区约 47 GiB，`/data0` 约 434 GiB；当前账户未核实到可写的 `/data0/tianqiuyu` |

CPU Offload 令 Reference 的 FSDP 前向准备依赖 CPU 端参数和搬运。已观察到持续文件页等待、内存压力和换出驻留，但短窗 swap I/O 较小，进程读计数也没有设备/文件归因。现有证据支持主机读取和内存压力参与阻塞，无法确定权重是否在反复读取、哪条请求导致 D、CPU Offload 是否触发本次问题，或 FSDP 准备区间究竟停在哪个同步点。Raylet 当前 spill 字节和回调队列均为零。没有足够证据把根因归到 Ray Spill、GPU 硬件或 PPO 算法。

### 管理员报障摘要

自 20:27 起多个旧 Ray/FSDP 进程阻塞，23:16 仍未推进。请协助采集上述 PID 内核栈、块层和文件页等待归因，检查 `/dev/sdb1`、根盘 `/dev/sda3` 及同盘 Swap `/dev/sda2` 的日志、读请求及设备状态，同时核查主机/cgroup 的 shmem 和换页来源。需要确认旧进程可安全退出的方式，以及能否分配可写的 `/data0` NVMe 运行目录。账号权限无法读取目标内核栈和内核日志。证据已保存，尚未发送给管理员。

## 119（euler）迁移评估

23:15 已通过现有账户只读核查。I/O 与内存 PSI `avg60` 均为 0%，可用 RAM 约 222.7 GiB，`/data1/tqy` 可写且剩约 4.6 TiB，根分区剩 222 GiB，`/dev/shm` 126 GiB。8 张 RTX 4090 各约 24 GiB，全部有计算任务，各卡只剩约 2 GiB。不具备迁移开跑条件。现有 63 双卡 launcher 的每卡 65,536 MiB 安全门槛也无法原样用于单张 4090。

如果 119 后续释放一张独占卡，可以优先考虑顺序运行同一份冻结 Reference 的 PyTorch 和 SGLang 对照，前提是峰值显存符合该卡容量。完整 PPO 要重新核验调度、GPU 拓扑和 Actor/Critic/Reference/Rollout/患者服务的整体驻留或分阶段加载布局。最快能复用 63 现有配置的迁移候选需要健康存储、两张同等级大显存 GPU 和独占或获准资源。迁移只需原始固定代码和兼容配置、正式 SFT/Reference、患者模型、两个训练病例及校验信息。Reference 的主权重文件已确认 16,381,517,208 字节。现有全量 checkpoint 启动门槛约 130 GB，还需单独预留模型资产和日志。迁移不需重训 SFT。

## 下一次唯一的验证路径

1. 主机资源达标后，只跑一次原两例真实轨迹捕获，复用既有补丁。保存 batch、Actor old log-prob、相同 Reference 权重与 tokenizer 文件清单 SHA-256、有效长度/mask 汇总、真实 Hydra 配置校验。两份评分输入使用同一受控 batch。
2. 顺序执行单卡非 FSDP PyTorch 和单卡 SGLang。逐 token 结果过预设误差线后，还需评估原 `low_var_kl`、实际聚合及系数下的 KL 差异。必要时只补原双卡 FSDP 对照。若原 FSDP 在健康环境可正常回传且资源满足，保留默认路径。SGLang 只在 FSDP 仍不稳定、数值和 KL 影响可接受且资源布局通过时作为可选后端。
3. 通过后运行一次真实原版 PPO，验收 Actor/Critic 优化器步数与参数变化、完整 checkpoint 保存和重载。当前无数值结果、无已选替代后端、无真实 PPO 更新、无可恢复 RL checkpoint，正式 RL 尚未获准。

[数值对照与 KL 检查](reference_parity/REPORT.md)
