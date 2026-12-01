# 断点验收

## 正式 SFT 保护

原 SSD checkpoint 路径 `/var/tmp/atpo-sft-formal.mzVNyyN7/global_step_64` 和正式 HF export 均存在。SSD tracker 为 64。已在 `/data1/tianqiuyu/atpo-original-reproduction-20261130/checkpoint-resume-20261130/archive/formal-global_step_64` 建立独立持久副本。复制后与源目录逐文件对照 SHA-256，13 份文件通过，包括两秩模型、AdamW、extra 和 DataLoader。保留原 SSD 文件。原始上游工作树未修改。

## RL Smoke

当前无可用于恢复验收的已完成 RL checkpoint。原版保存和加载路径已静态核对，恢复行为待首次完整 PPO 更新后验收。
