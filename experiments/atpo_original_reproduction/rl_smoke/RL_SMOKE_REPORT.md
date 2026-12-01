# 原始 ATPO Phase D/E Smoke

2026-12-01 在 amax 执行，使用正式 Qwen3-8B SFT HF 权重作为 RL Actor。原始上游固定在 `25af83688c06917f94245a4db06be7d0924c090c`，兼容修改应用在隔离 worktree。

| 验收项目 | 结果 |
| --- | --- |
| 正式 SFT 保护 | 已执行。HF 权重及原 SSD 状态保留，第 64 步完整断点持久副本的 13 份文件通过 SHA-256 |
| 患者和 verifier | 已执行。Qwen3-8B 经 SGLang 0.5.12 loopback 服务，4 个训练病例各经历 3 次 ASK，12 次反馈进入下一轮 Actor token |
| 原生 RL Rollout 与搜索 | 已执行。真实双卡 Ray/SGLang TP=2 载入正式 SFT 权重，经原版树搜索和在环 Critic，两个独立训练病例分别返回 2 和 3 条终止轨迹。运行日志也记录了真实患者服务 HTTP 200 及 Critic 批量预测完成 |
| 训练批 Reward、PPO 和参数变化 | 尚未通过。无训练步完成、PPO loss、KL、Actor/Critic 更新或参数增量回执 |
| RL checkpoint 和恢复 | 尚未验证。没有形成已确认的完整 RL checkpoint |
| 正式 RL | 尚未启动 |

## 运行阻塞

先处理固定版框架与当前版本之间的导入位置、Tokenizer 返回类型、分发包名和 Transformer API 差异。单卡患者进程占用 GPU 0 后，SGLang TP=2 的默认对称容量检查拒绝同机 Rollout。最终采用经项目 GPU 进程校验的具名检查配置及较低 Rollout 显存配额。Actor 和 Critic 使用 SDPA 适配本机 Transformers 5.6 的 FlashAttention 调用故障。原始训练和搜索公式保持固定。

最终真实搜索结束后，驱动未给出 PPO 完成回执。检查中 Ray 驱动、Agent Loop、WorkerDict 曾同时处于 Linux D（disk sleep），`/proc/pressure/io` 的 full avg60 为约 95%，约 12 GiB swap 已用。该观测定位到轨迹返回与下游训练之间的阻塞，尚未核实具体触发 I/O 等待的文件或调用。保留实际日志，发出本轮进程停止信号。后续现场检查确认旧进程仍在，并将最后可见阶段定位到 Reference log-prob 调用。[PPO 回传与 I/O 核查](PPO_HANDOFF_IO_AUDIT.md)

## 受控产物

运行与失败现场位于 `/data1/tianqiuyu/atpo-original-reproduction-20261130/rl-smoke-20261201`。患者、verifier、Ray 训练和各次失败日志均留在 amax。Git 交付包括传输适配、兼容补丁、启动脚本、验收说明及汇总。
