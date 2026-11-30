# 原始 ATPO 双卡 RL 可行性

**可组合出双卡配置，运行准入仍未通过。** 本轮只运行 Hydra 配置组合和静态资源检查。确认解析为 1 节点、2 GPU、SGLang TP=2、采样内存比例 0.35。未启动 Ray、rollout、患者请求或 PPO。

| 组件 | 发布脚本与源码 | 双卡建议 |
| --- | --- | --- |
| Actor | 两卡建议仍走原 FSDP，actor 参数和优化器支持 offload | 保留原 PPO、全局 batch、微批和 loss，参数与优化器放 CPU |
| Critic | 与 actor 同资源池，发布脚本中参数、优化器 offload 都关闭 | 开启 critic 两项 offload，保持 critic、warmup 与 in-loop 调用 |
| Reference | 同一资源池，原脚本已启用参数 offload | 保留 KL reference 与 CPU offload |
| Rollout | ActorRollout 同进程角色，SGLang 异步，原配置 TP=2，显存比例 0.70 | 和 actor 共用两张卡，先以 0.35 及释放缓存启动小型硬件测试。显存比例只是配置值，后续看实际峰值 |
| Reward | 原脚本使用 `mt_reward_manager` 和自定义奖励函数 | 保留原评分、终止及格式语义 |
| Tree Search | 发布脚本 M=128、N=4、阈值 1.2，开剪枝、critic 和 in-loop 价值 | 保留这些值，资源不足时先减少并发或每卡动态 token 容量。论文阈值差异另行明确 |
| 患者及 verifier | 上游由独立 API 调用，论文说明病人模型为 Qwen3-8B | 首选经授权的独立 endpoint。若需本地部署，优先额外独占的 GPU 或经过吞吐验收的独立主机 |

`mt_main.py` 将 ActorRollout、Critic、Reference 映射到 `global_pool`。`mt_trainer.py` 使用 `create_colocated_worker_cls` 合并同池的 FSDP worker groups，`max_colocate_count=1` 表示一个 colocated 进程组。Actor、Critic、Reference 或 Rollout 没有各自必须占一整张独立 GPU 的资源池要求。主入口的 8 来自 `trainer.n_gpus_per_node`，已在配置组合中成功覆盖。TP=2 整除两卡并不保证分布式运行、显存或内核兼容。逐个模型初始化、actor/rollout 切换、KV 工作集、主机内存、checkpoint 和患者端延迟还需轻量实测。

模型粗算以 BF16 8B 权重约 16 GB 为起点。两卡 FSDP 单个模型静态分片约 8 GB/卡，另有通信 gather、激活、KV、运行时和优化器开销。CPU offload 将部分 GPU 峰值转移到主机。不能只用两个显存空闲数相加判断 actor、critic 和 rollout 并存。当前缺少正式 SFT HF 输出及经过验证的患者服务。两张 GPU 有长驻负载且共享磁盘保存压力已观察到。建议先获得独立患者 endpoint 与两卡安排，再做分阶段初始化和真实小型 rollout。此建议保持原 H-MDP、奖励、扩展和 PPO 算法。

`preview_rl_2gpu.sh` 是可执行的安全配置预览。传入官方检出、预期正式 SFT HF 路径和官方 RL Parquet，脚本禁用 CUDA 并固定 `--cfg job`。实际运行应在后续授权的 RL smoke 阶段使用独立目录。若用源码启动，保留发布脚本行末的相同硬件 overrides，并在启动前替换患者 URL、评测路径与输出目录。不要以 Smoke 权重替代正式 SFT。

[原始启动脚本](https://github.com/Quark-Medical/ATPO/blob/25af83688c06917f94245a4db06be7d0924c090c/codes/recipe/atpo/run.sh) · [官方资源池](https://github.com/Quark-Medical/ATPO/blob/25af83688c06917f94245a4db06be7d0924c090c/codes/recipe/atpo/mt_main.py) · [共置初始化](https://github.com/Quark-Medical/ATPO/blob/25af83688c06917f94245a4db06be7d0924c090c/codes/recipe/atpo/mt_trainer.py)
