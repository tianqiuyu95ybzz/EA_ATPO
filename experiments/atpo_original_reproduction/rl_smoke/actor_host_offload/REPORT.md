# Actor CPU offload 峰值定位与两例 PPO 验证

## 结论

本轮没有完成 PPO 闭环。此前的 CPU 卸载保护事件已复盘，并实现了作用于 Actor 的缓存回收和分阶段内存记录。最新两例运行在更早的 Actor FSDP 梯度归约处再次失败，无法实测该回收对真实 Actor 卸载峰值的影响。患者服务、Rollout KV、Reference、Critic、PPO loss 和 30 GiB 主机保护均沿用已有配置。

## 上轮 CPU 内存证据

2026 年 12 月 4 日 22:45:16，Ray Plasma 实际使用 524,973 字节，容量约 3 GiB。当时不存在待分配或可溢出的 Plasma 对象。训练主进程仍会在 Actor RPC 返回后读取该批的 prompt、response 和分数，未提前释放该批。历史采样表明开始卸载前后主机可用内存约从 32.48 GiB 降至 29.54 GiB，连续几个一秒样本下降约 0.3–0.6 GiB/s。账号用量保持在约 220 GiB，Swap 从约 5.64 升至 7.20 GiB。旧日志没有卸载点的逐进程 PSS/USS 或 cgroup anon、file、shmem 同步快照。其他运行的共享内存采样不能直接归因给这一次。

固定版 VeRL 的 FSDP1 参数卸载通过原生 flat_param_to(CPU) 创建 CPU 分片。现有代码未找到可直接复用的 CPU 目的缓冲区。没有修改 FlatParameter 引用，也没有释放仍在使用的模型、优化器、调度器、RNG 或 Ray 对象。检查点保存和重载仍使用原 Worker 路径。

## 本轮改动

Actor 在更新函数结束、准备卸载时释放本次调用的本地 batch 引用，只回收已经空闲的 PyTorch 页锁定缓存与 libc 可归还页。记录 RSS、PSS、USS、进程 Swap、cgroup anon、file 减去 shmem、shmem、/dev/shm 用量及 PyTorch 页锁定池。记录未卸载前的 Actor Adam 步数范围。小规模实测中，缓存从 64 MiB 降到 0 MiB，Worker PSS 降低 64 MiB，活跃 GPU 张量值保持正确。这是受控缓存测试，没有把结果当作真实训练的回收量。

## 运行记录

| 63 上的运行目录 | 结果 |
| --- | --- |
| `rl-actor-host-trim-20261204` | 23:21:04 启动，Rollout 初始化阶段异常退出，未写出退出状态。未观察到内存保护或 cgroup OOM 事件，退出来源未知 |
| `rl-actor-host-trim-retry-20261204` | 原 8192 Actor microbatch token 上限。Critic RPC 成功，Actor 反向 FSDP reduce-scatter 的 2.32 GiB 分配失败，GPU 0 仅剩 2.28 GiB。状态 1 |
| `rl-actor-host-trim-4k-20261204` | Actor 的动态打包上限改为 4096，同样在 reduce-scatter 失败。状态 1 |
| `rl-actor-host-trim-4k-no-prefetch-20261204` | 增加 Actor 专用 FSDP backward_prefetch=None，其他角色维持默认。23:54:18 Critic RPC 返回，两 rank 各确认 Adam 步数 3，23:54:33 Actor 在同一笔分配失败。状态 1 |

最终运行账号峰值 210.51 GiB，整机最低可用 39.94 GiB，30 GiB 保护未触发。PyTorch Worker 报告已分配 79.78 GiB、已预留但未分配约 587 MiB。未启用 expandable_segments，因为本机 torch_memory_saver 会因此被禁用，破坏现有 Rollout 内存释放路径。最终运行 Plasma 在 Critic 回传附近约 1.55 MB。训练进程均已退出，患者服务 HTTP 200。

Actor 未完成更新或 RPC，PPO Loss、KL、梯度范数、Actor 参数变化、真实卸载峰值、checkpoint 重载和 Rollout 同步均未验收。未进入正式训练。下一步可先在小模型上核对 Actor FSDP 包装粒度或独立增加设备显存余量，再复用这套回收探针；当前证据不支持继续只调 microbatch 或关闭保护线。
