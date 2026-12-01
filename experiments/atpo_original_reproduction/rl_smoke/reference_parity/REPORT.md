# 冻结 Reference 的 SGLang 数值对照准备

记录时间为 2026-12-01 22:55–22:58（北京时间），服务器 amax，基线 `a2587a9563e792900124f2c4872af3860c486c3b`。本轮仅执行源代码和运行现场审计，并准备独立对照。尚无真实数值结果。

## 资源与可用输入

- `atpo-ppo-restart-20261201` 与患者服务仍在。Raylet、TaskRunner 和两张卡的 Reference rank 均观察到 `D / folio_wait_bit_common`。I/O PSI `full avg60` 约 93.9%，两卡利用率 0%，剩余显存约 47,241 / 72,842 MiB。两卡仍有本轮 Ray/SGLang 计算进程。此次没有停止、抢占或启动 GPU 作业。
- 两个原运行目录均没有 rollout 或 checkpoint 目录，也未找到 token batch 导出。首轮的真实树搜索有终止轨迹计数，但未持久化 PPO 输入 Tensor。上次 Reference preflight 的输入是原病例提示末尾片段，仅用来测 RPC，未生成真实 PPO 轨迹。本轮不会拿它代替真实 response，也不会将解码结果重新分词。
- 新增捕获补丁只在显式启用时从原生 trainer 取已经组好的真实 batch。它保存 `input_ids`、`attention_mask`、`position_ids`、`responses` 和 `response_mask`，以及已经由真实 Actor 计算的 `old_log_probs`，写入权限为 0600 的新文件，并在任何优化器更新前退出。原 token 文件和逐 token 数值仅留在受控运行目录。

## 原 Reference 口径

- 运行日志确认两张卡加载 `private/atpo-sft-formal-hf-20261201`。Reference 默认使用同一模型快照，由原 VeRL Worker 读取快照的 tokenizer。对照直接送入已保存的 IDs，且关闭重新模板化。原配置的温度为 1.0、FSDP 默认混合精度参数为 BF16，Smoke 使用 SDPA，关闭 remove padding。冻结模型只用于 Reference KL 打分。 [Reference Worker](https://github.com/Quark-Medical/ATPO/blob/25af83688c06917f94245a4db06be7d0924c090c/codes/verl/workers/fsdp_workers.py#L656-L680)
- PyTorch 路径使用原 attention mask 和 position IDs。序列形状是左填充 prompt 加右填充 response。标签与前一位置 logits 对齐，原代码取 `logits[:, -response_length-1:-1, :]`、按温度缩放，然后计算目标 token log-prob。Response Mask 决定比较位置，仍在注意力窗口中的患者反馈保持为上下文。 [VeRL 打分](https://github.com/Quark-Medical/ATPO/blob/25af83688c06917f94245a4db06be7d0924c090c/codes/verl/workers/actor/dp_actor.py#L249-L280) · [原生批构建](https://github.com/Quark-Medical/ATPO/blob/25af83688c06917f94245a4db06be7d0924c090c/codes/recipe/atpo/agent_loop.py#L636-L743)
- 63 本机的 `sglang-0.5.12.dist-info` 和 `sglang/srt/managers/io_struct.py` 已核对。原生接口可传 `input_ids`、`return_logprob`、`logprob_start_len`。对照以 `max_new_tokens=0` 发起 prefill-only 请求，从 `input_token_logprobs` 取分数，并校验返回的 token 顺序和数量。API 静态支持已确认，实际 SGLang GPU 请求未发出。 [SGLang 0.5.12 请求定义](https://github.com/sgl-project/sglang/blob/v0.5.12/python/sglang/srt/managers/io_struct.py)

## 已准备的对照与启动条件

1. 旧任务退出、I/O 恢复且 GPU 安全可用后，使用原两例和原树搜索配置创建**新隔离运行目录**。在固定上游 worktree 应用兼容补丁和本目录的 `capture_reference_fixture.patch`。明确通过 `ray_kwargs.ray_init.runtime_env.env_vars.ATPO_REFERENCE_FIXTURE` 传入绝对受控文件路径，且不启用 `ATPO_REFERENCE_PREFLIGHT`。只运行到真实 rollout 批捕获，不执行 PPO。确认文件来自原两例，并包含有效 response mask。
2. 使用同一个本地 BF16 Reference 快照，在单卡上分别执行下列两条路径。先结束 PyTorch 进程，再用单卡 SGLang 0.5.12 启动只监听 loopback 的相同模型，显式指定 BF16、TP=1、可容纳实际序列的 context length 以及与其他进程不冲突的显存配额。不得复用加载其他权重的患者端点。本步骤涉及两个引擎的独立进程，不假定可同时驻留。正式 Smoke 的并发 GPU 布局需另测峰值并核对 actor、critic、rollout、patient 和 reference 的资源总量。
3. 在 amax 的原 `atpo-cu130` 环境并将隔离 worktree 的 `codes/` 加入 `PYTHONPATH`，运行以下命令。模型路径、端口和受控输出变量由实际运行配置提供。

```bash
python compare_reference.py torch --fixture "$PRIVATE_BATCH" --model "$REF_MODEL" --torch-scores "$PRIVATE_TORCH"
python compare_reference.py sglang --fixture "$PRIVATE_BATCH" --port "$REF_PORT" --key-file "$PRIVATE_KEY" --torch-scores "$PRIVATE_TORCH" --summary "$PRIVATE_SUMMARY"
```

逐 token 对齐、shape、mask 和有限值是硬条件。数值阈值事先固定为平均绝对误差 ≤ 0.05 nats、P99 ≤ 0.20 nats、最大值 ≤ 0.35 nats。这是两例 BF16 对照的暂定验收标准。若有偏差，先查 token offset、两端归一化和计算精度，再确认 mask、位置及特殊 token。通过对照才允许实现可配置 Adapter。保留原 FSDP 路径，Actor/Critic、Reward、Advantage、PPO Loss 和树搜索保持原实现。

本地已验证捕获补丁可应用于固定上游与现有兼容补丁，Python 代码可编译，并用模拟响应核查左/右填充、患者反馈 mask 空位、偏移错误和非有限值拒绝。此检查没有执行模型计算。

| 项目 | 状态 |
| --- | --- |
| 本机 SGLang 0.5.12 原生 input_ids 接口 | 已核实 |
| 原两例真实 PPO token batch | 本轮未取得。现有运行未落盘，资源检查未通过 |
| SGLang 和非 FSDP PyTorch 数值对照 | 未运行 |
| FSDP 数值对照 | 未运行 |
| Adapter 与并发显存布局验收 | 未进入 |
| 真实 PPO 更新与 checkpoint 保存/重载 | 未运行 |

## 23:15 准入复查

63 仍存在 D 状态与严重 I/O 等待，119 当前每卡约剩 2 GiB。本轮没有 GPU 评分。[资源和迁移评估](../REFERENCE_BACKEND_ADMISSION.md)

在原 capture 补丁中将导出点移到真实 Actor old log-prob 回传后、Reference RPC 之前。对照脚本沿用原原生打分口径，额外使用上游的 `low_var_kl`、`seq-mean-token-mean` 和系数 0.01，在同一批实际 Actor old log-prob 处用 FP32 报告两后端 KL、加权损失差、最大单 token KL 差和关于 Actor log-prob 的最大梯度差。该比较是一阶诊断，完整 PPO 优化行为仍须真实 Smoke 核验。逐 token 阈值通过只标记为 `token_thresholds_passed`，后端选择还需结合 KL 和梯度差。KL 代码及补丁通过静态检查，未做实测。
