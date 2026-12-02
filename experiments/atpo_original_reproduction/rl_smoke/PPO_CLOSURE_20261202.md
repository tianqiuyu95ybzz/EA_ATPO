# 2026-12-02 原始 ATPO PPO 闭环验收

## 结论

63 的空闲资源在启动前恢复，原双卡 Reference 成功初始化但再次阻塞在 FSDP 前向准备。独立 RPC 未返回，预设 120 秒超时生效。没有进入本轮真实 PPO，未生成 RL checkpoint。已停止本次 PPO 进程树，患者模拟服务保持在线。因宿主机出现明确 I/O 阻塞，本轮未再启动 FSDP 或 SGLang 对照。

## 准入和配置

- 实查复现分支 HEAD 和 GitHub 远端均为 `330f040c5998f3a63e5f29bb71e79d74aa1b396f`。63 的原始上游为 `25af83688c06917f94245a4db06be7d0924c090c`。
- 13:38（北京时间）I/O 和内存 PSI `full avg60` 均为 0%，无 D 进程，240 GiB RAM 可用，Swap 已用 2.5 GiB。GPU 0/1 分别可用 71,634 / 97,237 MiB，唯一 GPU 计算进程是已运行的患者服务 PID 2146531，健康检查 HTTP 200。
- 新运行目录在可写的 `/data1`，剩约 1.9 TiB，满足 launcher 的 130 GB checkpoint 空间检查。正式 SFT 权重 `model.safetensors` 文件 16,381,517,208 字节，399 个张量区间连续覆盖数据段。配置与 tokenizer 文件存在，两个真实 Reference rank 加载成功。该检查验证文件结构和模型加载，本轮未重算全量权重哈希。
- 复用原 `launch_rl_smoke.sh`、兼容代码、Reference preflight、阶段标记和 checkpoint 重载校验。两例训练 Parquet 的 SHA-256 与旧运行一致，均为 `0b00e29ad8e21260d7c9d155c31d9485c07986c8c8cfe74ce7ba45dcb604b2a8`。训练仍为单步、双卡、原 Reference 和相同患者服务。
- 新增运行监控使用独立 Ray 临时目录。初始化上限 12 分钟，Reference RPC 上限 120 秒，全程含重载上限 30 分钟。持续 I/O PSI `full avg10` ≥90% 且本运行有 D 进程达到 75 秒也会结束运行。初次尝试复制工作树差异时遗漏未跟踪的阶段日志模块，13:40 以导入错误退出，未进入训练。补齐原模块后于 13:44:09 启动正式验收。

## 实际阶段

| 北京时间 | 结果 |
| --- | --- |
| 13:48:21 | Reference rank 0/1（2183528 / 2183529）均记录 `model_ready` |
| 13:51:23 | 主进程 PID 2182825 发出独立 Reference RPC，输入形状 `(2, 4080)`。两个 rank 各接收 `(1, 4080)`，CPU batch 就绪，进入 `fsdp_forward.enter` |
| 13:53:25 | 120 秒 RPC 超时触发。原始 rank 日志没有 `model_forward.enter`、log-prob 张量或回传 |
| 13:53:26 | 监控器只向本次 PPO launcher 的同 UID 进程树发出 SIGTERM。主进程和两个 rank 的状态均为 D，等待点 `folio_wait_bit_common` |
| 13:53:56 | PPO 会话已消失，`ppo.status=124`，机器无 D 进程，GPU 上只剩原患者服务，HTTP 200 |

13:51:24 的 I/O PSI `full avg60=36.22%`，13:53:36 停止后仍为 71.54%，内存 PSI `full avg60=22.85%`。两个样本间 I/O PSI 累计 `full total` 增加约 100.4 秒，采样窗口约 132 秒。13:53:56 I/O PSI `full avg10` 回落到 6.76%。可以确认测试期间出现广泛主机文件页 I/O 等待。具体文件、FSDP 准备函数内部操作及是否包含分布式同步等待仍未核实。

## 验收结果

| 项目 | 结果 |
| --- | --- |
| FSDP Reference 正常回传 | 未通过。双 rank 初始化及接收请求通过，FSDP 模型前向、有限 log-prob 和 RPC 回传未完成 |
| I/O 在运行期间保持正常 | 否。启动正常，预检时重现 I/O 阻塞 |
| PPO、Actor 和 Critic 参数变化 | 均未执行。无本轮真实轨迹、Advantage、Loss、KL、Grad Norm 或参数更新 |
| RL checkpoint | 未保存，未重载 |
| SGLang 对照 | 未启动。资源阻塞条件已触发，且本轮未到达真实 token 批捕获 |
| 正式 RL | 未达到准入条件 |

受控运行目录为 `/data1/tianqiuyu/atpo-original-reproduction-20261130/rl-closure-20261202`。启动脚本、实际 Hydra 配置、`log/ppo.log.tmp`、`log/watchdog.log`、`log/ppo.status` 和预启动失败日志都留在服务器。Ray rank 原始日志在 `/tmp/atpo-closure.zgcexxha/ray/session_latest/logs`。Git 只保存阶段证据与复现代码。
