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

## Critic 保存入口修复与 8B 集成复验（2026-12-05，北京时间）

固定源码 `25af83688c06917f94245a4db06be7d0924c090c`，基线报告 `26f99cdb50b621c43a62bbdc3595a18b69318dcf`。运行目录位于 63 的 `rl-critic-checkpoint-stream-20261205`。保持 30 GiB 主机内存保护、230 GiB 账号保护和现有 I/O 停机规则，未修改 Swap。使用相同正式 SFT 和两例 parquet。Actor 保存 RPC 和 Critic 保存 RPC 仍按原顺序串行。

### 峰值来源与独立验证

旧运行仅确认 Critic 保存 RPC 进入后停机，历史日志没有记录失败的具体语句。固定版 PyTorch 的 sharded state_dict hook 在 `offload_to_cpu=True` 时为每个参数创建 CPU shard，累计保留到模型写盘。使用实际 8B Critic 配置、FP32 参数分片和每 rank 28,871.2 MiB 的合成常驻 AdamW 状态独立复刻，排除小模型尺寸不足导致的错判。基线在 `model.state_dict()` 前后，两个 Worker 合计 PSS 上升 **28.20 GiB**，cgroup 匿名内存也上升约 28.20 GiB。普通文件页和共享内存未出现同量级增长。新路径同一阶段合计 PSS 仅增加约 1.3 MiB，GPU 多驻留约 14,436.6 MiB/rank 的分片。最初的 BF16 探针对应一半状态规模，未用于 FP32 节省量。

`ATPO_SMOKE_STREAM_CRITIC_CKPT=1` 仅用于 Critic。保持 FSDP sharded checkpoint 的每 rank 状态及原有文件结构，保留模型分片在 GPU，交给 PyTorch ZIP 序列化按 storage 搬到 CPU 写盘。额外的 CPU 峰值从一整份模型分片变成按 storage 的临时搬运。针对 Critic 增加 RPC、GPU 就绪、state_dict 建立、写盘、优化器和退出的各边界采样。计数包含 RSS、PSS、USS、cgroup anon/file/shmem、Swap、major faults、GPU 内存和去重后实际 storage 大小。启用同一开关时，Critic 重载通过 CPU mmap，Actor 重载路径不变。独立小 Qwen 已核对两个角色和两个 rank 的权重、AdamW、scheduler 与 CPU RNG，均能保存及恢复。

### 唯一一次 8B 集成执行

- 21:46:45 启动。Actor/Critic 双 rank 完成 AdamW Step 3，两个训练 RPC 都返回。CPU-only mmap 抽样核对两个角色的持久权重与正式 SFT，Actor/Critic 分别有 83,863,486 / 83,883,108 个抽样权重元素变化，四份 AdamW Step 均为 3。
- 22:15:54 Actor 保存已回传，两 rank 收到 Critic 保存 RPC。Critic 模型已经在 GPU，就绪阶段没有可见的额外主机分配。state_dict 建立前后，MemAvailable 约 38,797 → 38,818 MiB，cgroup anon 约 162,568 MiB，普通文件页约 15,035–15,037 MiB，shmem 约 45,624 MiB。每 rank 生成 14,435.6 MiB 的模型分片；GPU 0 全局空闲从约 70,100 降到 49,952 MiB。构建时 major faults 增加 178/207，未重现原保存入口的内存坠落。
- 22:36:54 Critic 保存 RPC 和整组 checkpoint 均返回，文件共 189,111,024,583 字节，包含 Actor/Critic 各 6 个分片及 DataLoader 文件。验证了全部 13 个归档的 ZIP 元数据及四份 scheduler/RNG 字段；全局完成标记为 1。权重及优化器按上述抽样核对，未做全量逐张量校验。
- 实际重载读到 Global Step 1，22:43:01 两个 Actor 模型分片加载完成。随后在 Actor 优化器加载完成前，整机最低 MemAvailable 29.93 GiB，账号约 220 GiB、Swap 12.00 GiB。22:49:50 看门狗记录 125。完整 AdamW、scheduler、RNG 恢复未验收。Critic 重载、Rollout 显存恢复、权重同步和下一轮采样未执行。保存产物保留，未自动重跑，患者服务复查 HTTP 200。

### 复现与后续边界

应用 `smoke_critic_checkpoint_stream.patch`，并将 `critic_checkpoint_memory.py` 放到 `pinned/codes/verl/workers/`。在上轮原配置中增设 `ATPO_SMOKE_STREAM_CRITIC_CKPT=1`。小测试与 8B State Dict 尺寸探针分别为 `test_critic_checkpoint_stream.py` 和 `probe_critic_checkpoint_scale.py`，后者用 `guard_checkpoint_probe.py` 复用同一内存线。完整 Step 1 checkpoint 已有，可单独验证恢复，无需再重做 PPO 更新或保存。优先检查 Actor 优化器重载时是否同时保留旧状态和新读入的张量。正式 RL 尚未准入。
