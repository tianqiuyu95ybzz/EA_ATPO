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
