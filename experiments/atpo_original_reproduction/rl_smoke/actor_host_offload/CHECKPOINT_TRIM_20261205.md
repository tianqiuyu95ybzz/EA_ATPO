# Actor checkpoint 保存收尾的主机内存修复

基线 `6d2cc328010468204b7a3fa9e4c7e4f870eca2bf`，固定原始 ATPO `25af83688c06917f94245a4db06be7d0924c090c`。来源是 63 上 `rl-actor-split-vocab-20261205` 的既有日志及其实际执行源码。30 GiB 主机保护、230 GiB 账号保护及完整 Critic checkpoint 均保留。

## 已有证据

- 北京时间 16:40:01 两个 Worker 都在 Actor 保存 RPC，合计 188.37 GiB PSS。16:40:20 Actor 模型、AdamW、附加状态和 tokenizer 已写完。几秒内用户内存从 193.07 回到 220.00 GiB，MemAvailable 从 64.08 降到 29.82 GiB，Swap 达 12.00 GiB。
- 源码确认 save 期间保留 CPU FSDP 模型序列化字典，随后写 AdamW。优化器的 state_dict 持有底层状态引用，不能把字典本身当成一份同等大小的 AdamW tensor 副本。活跃 Actor 与 Critic 训练状态也必须保留。
- Actor save 会先把参数加载到 GPU，保存后会再次发起 CPU 参数卸载。上一轮仅在更新后卸载使用了阻塞模式，save 收尾仍默认非阻塞。原日志未包含该次调用的精确阶段及 anon/file/shmem 同步快照，无法把 29.82 GiB 归因到某一次具体分配；日志足以将问题限制在 Actor 保存 RPC 内、Critic 保存启动之前。配置没有完整 HF 权重导出，tokenizer/配置写盘属于标准 checkpoint。
- 上一轮目录只有 Actor 分片，缺少 Critic、DataLoader 状态及全局完成标记。运行已退出，内存中的 Critic 无法从该目录恢复。

## 最小修复与验证

`smoke_checkpoint_host_trim.patch` 在每个保存对象序列化结束后立即删除临时 Python 引用，保持文件、内容和顺序。对已启用 `ATPO_SMOKE_TRIM_ACTOR_HOST=1` 的 Actor，复用页锁定缓存回收并在两 rank 同步后执行原生阻塞 CPU 参数卸载。保存阶段新增 Actor/Critic RPC 边界及 Actor host 内存记录。未改变 FSDP FlatParameter、PPO、Critic checkpoint 保存格式、Reference、树搜索、患者服务或 Rollout。

在 63 的 `rl-actor-checkpoint-trim-20261205` 执行双 rank 小 Qwen，Actor 使用已验收的词表拆分，Critic 使用原 Decoder Layer 策略。用弱引用验证开始保存 AdamW 时模型序列化字典已释放。两角色保存 12 个分片文件，重载后逐项核对参数、AdamW 张量与步数、scheduler 和 CPU RNG，两 rank 均通过；Actor 也通过阻塞卸载回 CPU 的设备断言。小测试使用处理器 stub，不代表完整患者 Rollout。

本轮未重跑 8B 训练。原 Critic 状态未落盘，无法从旧 Actor 分片直接继续完整重载。仍需一次集成 Smoke 才能测 8B 保存峰值、生成两角色完整 checkpoint 并验证 Rollout 恢复和同步。本轮结果不构成正式 RL 准入。

## 复现

将补丁应用到完成 Actor 词表拆分的固定版 `pinned/codes`。沿用原 Smoke 配置的 `ATPO_SMOKE_TRIM_ACTOR_HOST=1`。小模型测试在隔离工作目录执行：

```bash
PYTHONPATH="$PWD/pinned/codes" OMP_NUM_THREADS=2 \
  torchrun --standalone --nproc-per-node=2 test_checkpoint_trim.py "$PWD/tiny_checkpoint"
```

## 8B 集成验收（2026-12-05，北京时间）

在 63 的 `rl-integrated-checkpoint-trim-20261205` 只启动了一次正式 SFT 权重和原两例的 PPO Smoke。两例 parquet 与上次逐字节一致。执行前核对了 Checkpoint Trim 源码和 GitHub 基线 `8f4d793b2e34fba99859229bb913b7ee1c5cd438`。两卡均空闲约 84.5 GiB，患者服务健康，整机可用约 242 GiB，I/O 和内存 PSI full 均为 0。训练和内存阈值配置沿用前次。checkpoint 阶段改为检查分片增长、作业读写和阶段进展，不按全程 30 分钟截断正常磁盘写入。已有 30 GiB 主机保护、230 GiB 账号保护和 I/O 停机条件保留。

| 项目 | 结果 |
| --- | --- |
| Critic | 双 rank 更新、AdamW Step 2、RPC 回传均确认。阶段 allocated 峰值 63,698 MiB/rank。无持久 Critic 分片可做权重差抽查 |
| Actor | 双 rank AdamW Step 2、参数及优化器 CPU 卸载、更新 RPC 回传均确认。阶段 allocated 峰值 80,513 MiB/rank，更新边界全局空闲为 2,780 / 2,828 MiB。CPU-only mmap 抽查两个 rank 的已存分片，AdamW Step 均为 2，三个抽样权重合计 83,884,412 个参数值相对 SFT 有变化 |
| Actor checkpoint | 19:23:30 保存 RPC 返回。两个模型分片各 16,381,706,923 字节，两个优化器分片各 32,762,977,071 字节，两个附加状态分片各 15,141 字节；模型配置和 tokenizer 一同落盘 |
| Critic checkpoint | 19:23:30 进入 Critic 保存 RPC。19:23:40 看门狗按 30 GiB 主机保护停机，状态 125。Critic 仅创建空目录，DataLoader 文件和全局完成标记均未生成 |
| 完整重载和 Rollout | 未执行。未验证完整 Step 1 恢复、Rollout 权重同步或下一轮采样 |

Actor 模型分片写完后，MemAvailable 由约 38 GiB 回升到约 67 GiB。Actor 保存收尾时，cgroup anon 由保存入口约 158.6 GiB 降到 trim 后约 128.1–128.7 GiB，两 rank 空闲页锁定池计数在该次 trim 前后均为 22,528 MiB。Actor 重新 CPU offload 完成后，MemAvailable 约 37.7–39.5 GiB，Actor RPC 没有重现上轮退出前的卡点。随后 Critic 保存触发保护，最后采样 MemAvailable 29.99 GiB、账号内存约 220 GiB、Swap 12.00 GiB。现有时序只确认 Critic 保存 RPC 已进入且还没写出分片，该 RPC 内的具体分配未记录，不能将峰值确定归因到某一条代码。没有观察到 CUDA OOM，也没有完整 PPO Loss/KL 汇总落盘。

未重跑实验，原始日志、模型和部分 checkpoint 均留在 63。训练进程已退出，患者服务仍健康。完整 Critic 保存、重载和下一轮采样未验收，正式 RL 尚不准入。
