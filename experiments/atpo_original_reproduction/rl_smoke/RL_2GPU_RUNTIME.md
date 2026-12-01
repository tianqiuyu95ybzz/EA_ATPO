# 双卡 RL 运行环境

Smoke 启动前的资源检查观察到两张 NVIDIA RTX PRO 6000 Blackwell，GPU 0 和 GPU 1 分别约 71,632 和 97,237 MiB 空闲，连续五次均为低负载。GPU 0 的已知显存占用来自本次 loopback 患者模拟服务，单卡常驻约 25,596 MiB，含 BF16 权重、KV cache 和运行时。GPU 1 无其他计算进程。主机可用 RAM 约 238 GiB；`/data1` 约 1.9 TiB 可用；根 SSD 约 47 GiB 可用。RL 完整断点预期两组状态并存，因此候选路径选择受控 `/data1`。

原版资源池共置 Actor/Rollout、Reference、Critic。Smoke 保留 SGLang TP=2、在环 Critic、Reference/KL，启用参数及 optimizer CPU offload、设置 rollout 显存比例 0.35 和可释放缓存。首轮真实初始化之前已验证 CUDA 13 下 flash-attn BF16 kernel。Hydra 解析为 2 张 GPU、2 条官方训练记录、最多一个 PPO 训练步、M=4、N=2。

资源准入、CUDA kernel 与 Hydra 组合均已实际核对。两卡能否跑完整训练阶段仍以真实 Rollout 和 PPO 更新为准。

最终 Rollout 把显存比例降至 0.20，使用 Triton 及 eager 模式，并从同一正式 SFT 导出的 safetensors 直接初始化。这一单步配置保持 Rollout 缓存常驻，并避免从 dummy 权重开始。GPU 两卡 NCCL TP 与真实解码已成功，在环 Critic 已完成多个批次预测。后续训练步与多步权重同步尚待验收。
