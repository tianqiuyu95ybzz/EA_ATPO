# Rollout 分阶段显存管理与 PPO 验收

日期 2026-12-02（北京时间）。服务器 63（amax），实验分支基线 `ec2b433912da049f9b925ab0b9e8d60a3120de08`，上游固定 `25af83688c06917f94245a4db06be7d0924c090c`。继续使用原两例、原正式 SFT、原 ATPO 和已验证的冻结 FSDP Reference。没有重启患者服务。

## 建立基线

16:58，I/O 和内存 PSI 的 `full avg60` 均为 0%，RAM 可用 242 GiB，`/data1` 剩 1.9 TiB。GPU 0/1 可用 71,632 / 97,237 MiB，唯一 GPU 计算进程是原患者服务（25,596 MiB，HTTP 200）。

旧 OOM 时 GPU 0 有患者模型约 25.0 GiB、TP rollout scheduler 约 11.83 GiB、训练 Worker 约 57.61 GiB（含 Actor、Critic、FSDP、优化器及 CUDA）。旧日志的单卡 Rollout KV pool 为约 2.88 GiB，容量 41,825 tokens，上下文 40,960，配置静态比率为 0.20。Rollout 使用 eager，已关闭 CUDA Graph 和 piecewise CUDA Graph。Reference 使用已验证的独立阶段卸载，每卡回收 15,622 MiB。NVML/全局可用显存和 Worker 的 allocated/reserved 各自取样，避免把不同进程的占用重复相加。AdamW 的首次状态创建及临时张量无法从进程 RSS 或 nvidia-smi 单独拆分。旧栈定位在 AdamW 的临时张量分配。

## 实际释放

本机 SGLang 0.5.12 的 `release_memory_occupation` 和 `resume_memory_occupation` 支持显式 `kv_cache` 与 `weights`。Scheduler 要求完全空闲才能 release。补丁等待 AgentLoop gather 所有请求、Ray 回传、DataProto 拼接和统计汇总完成，才调用 Rollout TP master。患者端点独立。Smoke 路径只允许一个优化步骤。权重恢复与验证顺序为完成更新和重载后先恢复占用，再通过原 VeRL sharding manager 同步 Actor 权重，最后实际发出一次生成请求。启动已经载入真实权重，显式避免绕回旧适配器的 dummy 初次加载路径。

| 运行 | 结果 |
| --- | --- |
| `rl-rollout-kv-20261202` | 真实训练批返回后发现 Worker 包装层下的引擎字段定位错误，未执行更新；后改为进入实际 SGLangRollout |
| `rl-rollout-kv-retry-20261202` | 17:11:43 每卡 KV-only 释放使全局可用显存增加 3,320 MiB，Worker reserved 不变。实际 Reference 和 Advantage 通过。Critic AdamW 顺序路径仍尝试分配 2.32 GiB，GPU 0 当时仅剩 1.31 GiB。未确认完整 Critic 更新，无 checkpoint |
| `rl-rollout-park-20261202` | 17:19，KV 和 Rollout 权重分阶段释放使每卡全局可用显存增加 11,166 MiB。实际 Reference 和 Advantage 通过，17:19:48 双 rank 进入 Critic 更新。17:19:55 两卡利用率均为 100%，全局显存分别已用 92,370 / 76,283 MiB。之后 SSH 认证可成功，远程命令多次无响应，后续执行结果尚待核验 |

### 可核验的阶段显存（MiB）

| 阶段 | rank | 全局可用 | PyTorch allocated | PyTorch reserved | PyTorch peak allocated |
| --- | ---: | ---: | ---: | ---: | ---: |
| KV-only 释放前 | 0 | 40,476 | 16,818 | 18,088 | 40,741 |
| KV-only 释放后 | 0 | 43,796 | 16,818 | 18,088 | 40,741 |
| KV-only 释放前 | 1 | 66,778 | 16,818 | 17,390 | 40,741 |
| KV-only 释放后 | 1 | 70,098 | 16,818 | 17,390 | 40,741 |
| KV+权重释放前 | 0 | 40,472 | 16,818 | 18,088 | 40,741 |
| KV+权重释放后 | 0 | 51,638 | 16,818 | 18,088 | 40,741 |
| KV+权重释放前 | 1 | 66,774 | 16,818 | 17,390 | 40,741 |
| KV+权重释放后 | 1 | 77,940 | 16,818 | 17,390 | 40,741 |
| KV+权重，Critic 更新入口 | 0 | 67,302 | 1,196 | 2,378 | 1,196（本阶段计数重置） |
| KV+权重，Critic 更新入口 | 1 | 93,710 | 1,196 | 1,574 | 1,196（本阶段计数重置） |

## 验收状态

已验证真实轨迹收集及 KV-only、KV+权重释放，显存增量由 CUDA 全局数据确认。当前最后一次运行的 Critic 仅确认进入更新，Actor、实际 optimizer step、Loss/KL/gradient、权重变化、checkpoint 保存和加载，以及 Rollout 恢复和 Actor 同步均还未取得可核验回执。SSH 失去远程命令响应之后没有重复提交 GPU 作业，也未向现有实验或患者服务发送停止信号。此时不满足正式 RL 工程准入。

当前日志和真实配置保留于 `/data1/tianqiuyu/atpo-original-reproduction-20261130/rl-rollout-park-20261202/`。监控文件 `log/watchdog.log`，PPO 输出 `log/ppo.log.tmp`（正常退出后为 `log/ppo.log`），Ray 原始 rank 日志 `/tmp/atpo-closure.njah2jqn/ray/session_latest/logs`。采用以往补丁链后应用本轮 `rollout_kv_phases.patch`，并通过 launcher 的 `ATPO_SMOKE_RELEASE_ROLLOUT_KV=1` 和可选 `ATPO_SMOKE_RELEASE_ROLLOUT_WEIGHTS=1` 开关启用。

[补读 Critic 结果与阻塞式卸载对照](CRITIC_OFFLOAD_20261202.md)
