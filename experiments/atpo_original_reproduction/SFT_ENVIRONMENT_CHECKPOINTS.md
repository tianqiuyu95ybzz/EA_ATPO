# SFT 运行环境与 checkpoint 清单

- 上游 ATPO `25af83688c06917f94245a4db06be7d0924c090c`，实际 VeRL Trainer blob `9e65fe6be6a107512d9f05d17c5b820b5291678b`。Base `Qwen/Qwen3-8B` revision `b968826d9c46dd6066d109eabc6255188de91218`。
- 环境为既有 `atpo-cu130`。Python 3.11.15、PyTorch 2.11.0+cu130、CUDA 13.0、NCCL 2.28.9、Transformers 5.6.0。驱动 580.95.05，RTX PRO 6000 Blackwell ×2。
- 真实运行默认用双卡 NCCL，BF16 FSDP1 CPU offload，SDPA，每卡 allocator 上限 28 GiB。CPU offload 仅用于本轮每秩单 microbatch 的 Smoke。启动脚本未安装或升级依赖。
- 原始正式 SFT 数据 4,157 行，JSONL SHA-256 为 `772585c937180ab625833d220b972e89c41945cd20a824a8c2a3d50f9fc3be73`。全量 Parquet SHA-256 为 `4d0a1398f8d5325c5beed4477c84786429a361a8e042b29857065096e93558ea`。
- 旧 `private/sft-smoke/global_step_1` 缺优化器完整性和续训元数据。旧 `private/sft-smoke-hf` 的 8B HF 导出已通过 CPU 前向和生成，仅为旧一步 Smoke 推理权重。
- 新断点目录保留在 amax 本机受控 SSD。实际运行的 `resolved_save.yaml`、`resolved_resume.yaml` 与每秩保存参数明细留在受控日志目录。Git 只保存配置模板、脚本和汇总。

| 工程断点 | 包含 |
| --- | --- |
| SSD `global_step_1` | 两秩模型、AdamW、调度器/RNG、数据加载器，已实际被重启载入 |
| SSD `global_step_2` | 同样完整的原生文件，tracker 指向 2，完成写入与核验 |

受控复现目录下的 checkpoint-resume-20261130/checkpoints/ssd 指向服务器本地 SSD 的权限 0700 目录。该工程记录与正式 SFT 和上一轮 HF Smoke 输出分开。未把约 98.3 GB 的状态文件或患者数据上传。正式 SFT HF 输出尚不存在。

实际 Smoke launcher SHA-256 为 d8ac05f66ae7d82ec984c3aa7407579cd9e5cbe11fcd026aa492cab159c90fd3，配置的 SHA-256 为 49fcb42bc20b0b49ef79977b017b63d2f286288f6fd98550891e4f5c4cc49f9f。发布版仅调整正式候选的 allocator 上限和 CPU offload，Smoke 的配置及分支语义保持一致。
