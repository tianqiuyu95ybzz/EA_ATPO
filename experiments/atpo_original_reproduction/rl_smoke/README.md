# 原始 ATPO Phase D/E

[RL 源码审计](RL_SOURCE_AUDIT.md) · [患者服务](PATIENT_SIMULATOR.md) · [双卡实际运行](RL_2GPU_RUNTIME.md) · [Smoke 结果](RL_SMOKE_REPORT.md) · [断点验证](CHECKPOINT_VALIDATION.md) · [下一阶段](NEXT_RL_PLAN.md)

复现使用私有运行目录和固定的官方代码提交。将本目录中的脚本复制到运行目录，创建新的官方 worktree `pinned`，使用 `git -C "$RUN/pinned" apply "$RUN/runtime_compat.patch"` 应用兼容补丁。把 `patient_transport.py` 安装为隔离 worktree 中的 `codes/recipe/atpo/api_request_async.py`。通过 [服务启动脚本](serve_patient.sh) 在 loopback 上提供 Qwen3-8B 服务，使用本机受控的 `patient.key`。

`prepare_smoke_data.py` 从已有官方训练 Parquet 取固定前两条。在隔离的官方 `codes` 目录导入原版 ATPO 模块，用 `check_patient_service.py` 验证服务和 Actor 的历史 token。启动脚本以 `preview` 输出 Hydra 配置，以 `run` 执行一次最小 PPO 尝试。功能结果以报告记录为准。
