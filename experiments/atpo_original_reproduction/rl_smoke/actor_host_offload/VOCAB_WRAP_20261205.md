# Actor 词表层 FSDP 包装验证

2026-12-05 北京时间，amax，原始 ATPO 固定版 `25af83688c06917f94245a4db06be7d0924c090c`。原两例、4K Actor 动态 microbatch、AdamW、PPO、Reward、Critic、Reference、树搜索和患者服务沿用 `0b3e40ddf4d1609492c47cc9736c9553fb06ccda` 的实验配置。30 GiB 主机保护与 230 GiB 账号保护继续生效。

## 归约定位及对照

原策略已经包装 36 个 Qwen3 Decoder Layer。未共享权重的 embedding 和 lm_head 留在同一根 Unit。每份 622,329,856 参数，根还含 4,096 个 norm 参数。两卡 FP32 reduce-scatter 输出预计 2,489,327,616 字节（2.318 GiB），与失败分配匹配。旧 OOM 记录 GPU 0 空闲 2.28 GiB，PyTorch allocated 79.78 GiB，reserved but unallocated 586.59 MiB，Worker 含非 PyTorch 占用 81.21 GiB。这些数据不单独归因 NCCL 缓冲区。

新策略保留 Decoder Layer 包装，分别包装 embedding 和 lm_head，仅 Actor 且显式启用。正式运行实测为 39 个 Unit，每个 Decoder Layer 为 192,946,432 参数，根为 4,096 参数（归约输出 8 KiB），两个大 Unit 分别为 622,329,856 参数，归约输出各 1.159 GiB。小 Qwen 等价性测试在两张 GPU 上使用真实 NCCL/FSDP、前向、反向、reduce-scatter 和同一 AdamW，原/新 Loss 都为 5.5128483772，逐参数梯度和更新后权重最大绝对差为 0。小测试 allocated 峰值分别为 18,627,072 和 18,908,672 字节，不能外推总显存峰值。

## 8B 两例端到端结果

16:12:05 启动。Critic RPC 正常返回。16:18:13 两个 Actor 完成更新并记录 AdamW Step 4。双卡峰值 allocated 80,513 MiB/rank，Actor 更新返回边界 CUDA 全局空闲 2,780 / 2,828 MiB，reserved 81,832 / 81,784 MiB，未出现 CUDA OOM。页锁定缓存清理从 65,536.1 MiB 降至 22,528.0 MiB/rank，整机可用从 38,798.6 MiB 升到约 129,680 MiB；账号 shmem 从 131,640.5 MiB 降至 45,624.5 MiB，/dev/shm 文件系统约 567 MiB。参数与优化器卸载均完成，16:18:48 Actor RPC 返回并开始保存。

Checkpoint 持续落盘超过原独立时限的预期，因此 16:24:22 用 checkpoint 扩展监督接管，保留同一内存阈值和持续 I/O 停止条件。16:40:20 已保存 Actor 两个模型分片（各 16,381,706,923 字节）、两个优化器分片（各 32,762,977,071 字节）、附加状态和 tokenizer。随后可用 RAM 降至 29.82 GiB，账号 220.00 GiB，Swap 12.00 GiB，监督器停止该作业。未进入 Critic 保存，没有全局完成标记，也没有执行 checkpoint 重载或 Rollout 同步。未从常规日志取到完整 PPO Loss/KL/梯度汇总。作业进程已退出，患者服务 HTTP 200。

CPU-only mmap 只读核验已完成的 Actor 分片，两个 rank 的 Adam step 均是 4。与正式 SFT 比较，抽样的三个参数合计有 83,873,811 个元素发生变化。当前资产是 Actor 部分 checkpoint。原 VeRL 序列化优化器时使用分片布局相关的原生 `optimizer.state_dict()`，同布局完整重载和跨布局优化器恢复均未验收。下一卡点是 Actor checkpoint 写完至 Critic 保存启动之间的主机峰值。下一轮应在这个边界记录并回收临时状态，保留 30 GiB 保护。未启动正式训练。

## 复现

使用前一轮 `REPRODUCE.md` 的配置；先复制 `actor_vocab_wrap.py` 到 `pinned/codes/verl/workers/` 并应用 `smoke_actor_split_vocab.patch`，然后再设 `ATPO_SMOKE_SPLIT_ACTOR_VOCAB=1`。原配置在该变量没有设置时保持原布局。小测试从运行目录执行 `PYTHONPATH=$PWD/pinned/codes/verl/workers OMP_NUM_THREADS=2 torchrun --standalone --nproc-per-node=2 test_vocab_wrap.py`。原始日志与权重仅留在 63 的 `rl-actor-split-vocab-20261205`。
