# 官方配置和资产审计

## 固定版本与数据

上游 HEAD 为 `25af83688c06917f94245a4db06be7d0924c090c`。在 amax 创建独立检出。原始 V3 目录与既有实验保持原样。V3 审计分支基于已有的候选分支实验提交 `2716b1ac62b77df97fde3a3c42a06172f2954d7e`，服务器原工作树仍是迁移分支 `f3fb006ebcfc464911d43520def073cbb95a0eda`。

| 资源 | 核查结果 |
| --- | --- |
| SFT | 固定提交实际文件为 `dataset/sft_training_data.jsonl`，4,157 条 prompt/response 训练记录，15,760,785 字节。SHA-256 `772585c937180ab625833d220b972e89c41945cd20a824a8c2a3d50f9fc3be73` |
| RL | 固定提交实际文件为 `dataset/merged_train_dataset.jsonl`，14,256 条，43,067,603 字节。SHA-256 `434a6734dce931262f2ed9e3201a3751e57db3609b1612ab9666835ac8832fdc` |
| 历史数据 | `ATPO_fact` 同名文件与上述官方字节一致 |
| Base | Qwen3-8B `b968826d9c46dd6066d109eabc6255188de91218`，复用已验证的五个权重分片及模型和词表文件。论文未给出快照 SHA |
| 历史 SFT | 1.7B（可见 step 16296，另有 HF 导出）及 4B（step 4074），不适用本轮 8B 血统 |
| 历史 RL | ATPO_baseline 的 1.7B checkpoint 至 step 10500，ATPO_fact 的改版 checkpoint 至 step 2000。目录及配置存在，未重新加载不适用的训练链 |
| Attempt20 | 历史归档记录为原始 8B 加两次 PPO 工程更新，未从 SFT 初始化。旧 PFS 在 amax 未挂载 |
| 作者 8B 权重 | 未发现可验证的已完成 SFT 或 SFT→ATPO 8B 权重 |

4,157 条 SFT 记录中，2,888 个目标含 ASK 协议、1,269 个含最终答案协议。所有 prompt 已有 assistant header，所有 response 已以 `<|im_end|>` 结尾。原单轮 Trainer 默认会再应用 chat template 并另加 EOS，所以兼容适配层保留原始文本和 token 边界。源码 README 使用不同文件名，本轮按实际 Git 树和历史指纹锁定资产。论文报告 1,269 个完整 SFT 对话，公开文件提供这些格式的分步监督记录。作者确认使用 VeRL FSDP Trainer、batch size 128、2 epochs。论文未公开可唯一恢复的 SFT 学习率、序列长度、精度和保存频率。Smoke 的工程配置不能作为作者完整训练配置。[原始仓库](https://github.com/Quark-Medical/ATPO/tree/25af83688c06917f94245a4db06be7d0924c090c) · [作者回复](https://github.com/Quark-Medical/ATPO/issues/5) · [论文 §4.1](https://openreview.net/pdf?id=2bv3B8B9bl)

## RL 论文与发布脚本

| 项目 | 论文 | 固定版本发布脚本 |
| --- | --- | --- |
| Assistant | SFT 后 Qwen3 初始化 actor 和 critic | `ACTOR_LOAD` 为待填写路径 |
| Reward | 正确 +3、错误 0、无效 −1 | 正确系数 3。最终回报和格式、终止细节仍需逐项验证 |
| 优化器学习率 | Actor 1e−6、Critic 1e−5 | 一致 |
| 折扣及 KL | γ=1、β=0.01 | γ=1，开启 0.01 actor KL loss，关闭 reward KL |
| 树扩展 | N=4，预算 128，U1+U2 α=0.3、τ=1.5 | 4/128，启用剪枝和 Critic，阈值 1.2 |
| Critic warmup | 5 steps | `trainer.critic_warmup=4`，未证明步号语义等效 |
| 资源与参数 | 异步搜索及 KV cache | 8 GPU、SGLang rollout、TP=2、总 2 epochs、最多 10 assistant turns，1024/4096 prompt/response token 上限 |

被推荐的 VeRL 基准 SHA 为 `91ee0a2c08d84b6c9aba97fb1c581c88bdfccb37`。本次实际执行取官方 ATPO 发布树所附的 VeRL Trainer，并记录 Python 包与 GPU runtime 差异。正式 RL 选用论文阈值还是发布默认值须在运行配置显式标记。上游多轮患者和 verifier 使用独立 API，论文指定 Qwen3-8B 病人模型及原子事实约束。本机尚无已确认可访问的作者服务配置。[发布 RL 入口](https://github.com/Quark-Medical/ATPO/blob/25af83688c06917f94245a4db06be7d0924c090c/codes/recipe/atpo/run.sh) · [论文实施细节](https://openreview.net/pdf?id=2bv3B8B9bl)
