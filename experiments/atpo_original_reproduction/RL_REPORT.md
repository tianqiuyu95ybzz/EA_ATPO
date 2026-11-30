# 原始 RL 进度

已用官方 `mix_data_jsonl.py` 转换全部 14,256 条 RL 训练记录。脚本参数使用不带扩展名的数据 stem。Parquet 有 prompt、ground_truth、agent_name、extra_info、data_source、index、reward_model。输出 SHA-256 `d5e633d86b897b0020babccc650cd0639d0f8bf656c61664b4aa5100fa884429`，留在受控目录。原始 `recipe.atpo.mt_main` 导入通过。原始 `TreeSearchManager` 在 CPU 完成了两条合成轨迹的前沿展开与终止测试。

尚未启动 RL Trainer、rollout 或训练更新。原入口预设 8 GPU 的联合 actor、critic、reference 和 SGLang。当前 2 卡仍有活动任务。本机登录会话未配置患者 API 凭据，历史服务日志不能证明原服务仍可访问。当前没有可信完成的正式 Qwen3-8B SFT checkpoint 供 `ACTOR_LOAD` 使用。

RL smoke 的前提是正式 SFT 输出、可验证的患者服务，以及有记录的两卡或更多卡资源安排。论文的阈值及 warmup 与发布脚本差异见配置审计。后续使用真实患者模拟 API 和原版 ATPO/PPO，验收实际策略参数更新、搜索预算、终止、备份及训练恢复。
