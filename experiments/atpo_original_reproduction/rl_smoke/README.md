# 原始 ATPO Phase D/E

[RL 源码审计](RL_SOURCE_AUDIT.md) · [患者服务](PATIENT_SIMULATOR.md) · [双卡实际运行](RL_2GPU_RUNTIME.md) · [Smoke 结果](RL_SMOKE_REPORT.md) · [PPO 回传与 I/O 核查](PPO_HANDOFF_IO_AUDIT.md) · [Reference 复核和报障摘要](REFERENCE_LOGPROB_DIAGNOSIS.md) · [断点验证](CHECKPOINT_VALIDATION.md) · [下一阶段](NEXT_RL_PLAN.md)

复现使用私有运行目录和固定的官方代码提交。将本目录中的脚本复制到运行目录，创建新的官方 worktree `pinned`，使用 `git -C "$RUN/pinned" apply "$RUN/runtime_compat.patch"` 应用兼容补丁。把 `patient_transport.py` 安装为隔离 worktree 中的 `codes/recipe/atpo/api_request_async.py`。通过 [服务启动脚本](serve_patient.sh) 在 loopback 上提供 Qwen3-8B 服务，使用本机受控的 `patient.key`。

`prepare_smoke_data.py` 从已有官方训练 Parquet 取固定前两条。在隔离的官方 `codes` 目录导入原版 ATPO 模块，用 `check_patient_service.py` 验证服务和 Actor 的历史 token。启动脚本以 `preview` 输出 Hydra 配置，以 `run` 执行一次最小 PPO 尝试。功能结果以报告记录为准。

资源复核通过后，可在新隔离 worktree 上追加 `git -C "$RUN/pinned" apply "$RUN/ppo_phase_trace.patch"`。以 `ATPO_PPO_PHASE_TRACE=1 bash "$RUN/launch_rl_smoke.sh" preview` 核对 Ray 的环境变量，再用同一配置将 `preview` 改为 `run`。查看日志前缀 `ATPO_PPO_PHASE`。诊断字段限元信息，完整日志保留在服务器受控目录。

复跑时依次应用 `reference_preflight.patch` 和 `resume_smoke_probe.patch`，开启 `ATPO_REFERENCE_PREFLIGHT=1 ATPO_PPO_PHASE_TRACE=1`。Reference 在正式 rollout 前使用同两例的实际 prompt token 做独立 RPC，验证返回维度及有限值。测试批不进入 PPO。原版单步完成并保存后，用相同 trainer 的原版加载入口验证 Actor、Critic 和 DataLoader 恢复。启动日志先写 `log/ppo.log.tmp`，退出后改名为 `log/ppo.log`，避免触发保护既有日志的启动检查。

[Reference 后端准入、管理员报障摘要与 119 迁移评估](REFERENCE_BACKEND_ADMISSION.md)

[PPO 闭环验收 2026-12-02](PPO_CLOSURE_20261202.md)

[Reference 脱离 CPU offload 的双卡实测](REFERENCE_GPU_RESIDENT_20261202.md)

[Rollout 分阶段显存管理与 PPO 验收](ROLLOUT_MEMORY_20261202.md)

[Critic 更新与卸载复核](CRITIC_OFFLOAD_20261202.md)
