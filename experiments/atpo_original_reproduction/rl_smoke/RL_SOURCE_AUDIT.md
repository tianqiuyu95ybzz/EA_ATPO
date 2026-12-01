# 原始 ATPO RL 源码审计

上游固定为 `25af83688c06917f94245a4db06be7d0924c090c`。运行时另建隔离 worktree。RL Actor 和 Critic 的初始化路径均指向已完成 64 步的 Qwen3-8B SFT HF 导出。

| 环节 | 固定源码中的实现 |
| --- | --- |
| 启动 | `run.sh` 调用 `recipe.atpo.mt_main`，本地主 Ray 驱动创建任务与角色池；Actor/Rollout、Critic、Reference 走同一个全局设备池 |
| ASK 与患者回复 | `UserAssistantAgentLoop.run` 从 `extra_info.prompt` 创建消息。只在患者端 prompt 传入 atomic facts，另用问句与已有对话请求重复或复合问题分类，返回的患者文本作为 HumanMessage 进入下一轮 |
| 树搜索 | `TreeSearchRunner.run` 按 M/N 预算并发展开，保留终止检查和在环 Critic 查询。发布脚本开启 pruning，分支筛选使用方差及父子价值差，默认 M=128、N=4、阈值 1.2 |
| Reward | `TreeSearchRunner` 调用 `calculate_single_turn_reward`，并逐节点计算价值反馈。发布配置的 `mt_reward_fn` 导出函数本身是空函数，运行路径还依赖树节点输出以及 `mt_reward_manager` 对轨迹数据的处理 |
| PPO | `mt_trainer.fit` 读取 rollout，取 Actor 旧 log-prob、Reference 和 Critic 值。若已有优势与 returns 则走预计算分支，否则走配置的 GAE。先更新 Critic，Actor 在达到 `critic_warmup` 后更新 |
| 断点 | 保存 Actor、Critic 两组 checkpoint，以及 DataLoader 和全局 tracker。恢复入口根据 tracker 或显式路径读取两组和 DataLoader |

Smoke 计划使用 2 条官方训练记录、M=4、N=2、最多 4 个 assistant 回合。把发布的 Critic warmup 从 4 缩短到 1，使单步运行能覆盖两种更新。保留 PPO、在环 Critic、剪枝及 Reward。以上为源码和 Hydra 配置核查，运行结果另见实验报告。

[启动配置](https://github.com/Quark-Medical/ATPO/blob/25af83688c06917f94245a4db06be7d0924c090c/codes/recipe/atpo/run.sh) · [RL Trainer](https://github.com/Quark-Medical/ATPO/blob/25af83688c06917f94245a4db06be7d0924c090c/codes/recipe/atpo/mt_trainer.py) · [患者、树搜索与轨迹](https://github.com/Quark-Medical/ATPO/blob/25af83688c06917f94245a4db06be7d0924c090c/codes/recipe/atpo/user_assistant_agent_loop.py) · [Reward](https://github.com/Quark-Medical/ATPO/blob/25af83688c06917f94245a4db06be7d0924c090c/codes/recipe/atpo/mt_reward_fn.py)
