# 2026-12-02 无 NVMe 项目目录的 Reference 验收

服务器 63（amax），本轮基线 `8e7ed41e7f42856988984d0ae71320ef1924ea8f`，上游固定 `25af83688c06917f94245a4db06be7d0924c090c`。模型和运行目录均沿用 `/data1`。患者服务没有重启，后续健康检查 HTTP 200。各次使用同一正式 SFT 和固定两例，训练数据 SHA-256 是 `0b00e29ad8e21260d7c9d155c31d9485c07986c8c8cfe74ce7ba45dcb604b2a8`。原 ATPO 的树搜索、奖励、Advantage 和 PPO 目标保持原实现。

| 运行目录 | 结果 |
| --- | --- |
| `rl-ref-resident-20261202` | 可选关闭冻结 Reference 的 FSDP CPU offload。两个 rank 确认 `enabled=False`。预检约 5.9 秒得到有限的 CPU Tensor `(2, 3072)`。真实两例分别产生 1 和 3 条终止轨迹。Reward、Actor old log-prob、真实 Reference、Critic value 与 Advantage 全部通过。Critic AdamW 在 GPU 0 申请 370 MiB 时 OOM |
| `rl-ref-release-20261202` | 测试仅撤销 Python 引用和清理缓存，rank 分配量在 MiB 精度下均仍为 16,818，未能释放 Reference 参数主体，Critic 再次 OOM。此中间尝试代码只留在服务器，不是提交的最终释放方法 |
| `rl-ref-offload-after-20261202` | 在实际 Reference log-prob 回传后、Critic 前，调用现有 VeRL FSDP 卸载函数。rank 分配量各从 16,818 降至 1,196 MiB，回收 15,622 MiB。I/O 超时未触发。Critic 默认批量 AdamW 在 `torch._foreach_sqrt(device_exp_avg_sqs)` 申请 1.16 GiB 时 OOM |
| `rl-critic-single-tensor-20261202` | 保留上述释放阶段，Critic AdamW 使用 `foreach=False` 并保持其他超参数。原两例各生成 2 条终止轨迹，Reference 和 Advantage 通过，回收量仍为每卡 15,622 MiB。但 `_single_tensor_adam` 同样申请 1.16 GiB，GPU 0 只有 394.12 MiB 可用，未完成 Critic 更新 |

最后一次 OOM 时 GPU 0 约 94.97 GiB 总显存，患者服务约占 25.00 GiB，SGLang rollout 子进程约占 11.83 GiB，当前训练 Worker 含非 PyTorch 内存约占 57.61 GiB。该数据是 OOM 现场，不代表独立模型常驻显存。退出后系统无 D 进程，GPU 上只剩健康的原患者服务。

## 判定与复现

GPU 驻留让原 FSDP Reference 在本轮的预检和真实训练批上都回传成功。这个对照显示可以避开之前的 Reference 阻塞，不能单独证明 CPU offload 是文件页 I/O 异常的唯一根因。当前实测的主阻塞已转为 Critic 优化器峰值显存。四次尝试均无 checkpoint。Critic 没有完整更新回执，未到达 Actor 更新，因此不存在已验收的 PPO 步数或参数变化。

按顺序在固定上游工作树应用原兼容与阶段日志补丁，再应用 `reference_gpu_resident.patch`、`release_smoke_reference.patch` 和 `smoke_critic_no_foreach.patch`。当前已修改的 launcher 通过三个可选环境变量启用这些资源适配，默认行为与原 launcher 一致。阶段释放只允许一次训练步且禁用训练前与周期验证。训练仍沿用原 `closure_watchdog.py` 有界监督和相同患者 endpoint。

```bash
ATPO_REF_GPU_RESIDENT=1 ATPO_RELEASE_SMOKE_REFERENCE=1 ATPO_SMOKE_CRITIC_NO_FOREACH=1 \
  python closure_watchdog.py
```

后续需要先为 Critic 和 Actor 优化器确认显存余量。可在不更改原患者服务的情况下单独核查 TP=2 rollout KV cache 是否能缩减，或安排患者模型使用独立 GPU 资源。原 RAM、磁盘和模型资产未迁移，SGLang Reference 替代未启用。下一次只在新布局通过资源验收后执行相同真实两例，验证 Actor/Critic 参数变化和可恢复 checkpoint。服务器四个运行目录各保留实际 Hydra 配置、原始日志、监控阶段和退出状态。
