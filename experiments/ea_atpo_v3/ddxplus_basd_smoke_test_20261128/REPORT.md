# DDXPlus 官方 BASD 单病例验收

**2026-11-29 在 63（amax）通过。** 英文 v2 验证集及两个元数据文件已从官方 Figshare 恢复，上一轮数据访问阻塞已解除。上一轮停止记录保留在 [BLOCKED_20261128.md](BLOCKED_20261128.md)，其提交为 `1615d6a00c9a766180e76df91ea0397bf6ff312b`。服务器项目检出仍在干净的迁移分支 `f3fb006ebcfc464911d43520def073cbb95a0eda`，报告通过独立分支提交。

## 数据与来源

下载前在服务器项目及已登记数据位置查重。官方发布的三个文件存放于 Git 工作树以外的受控目录。只取 Validate 及两个元数据文件，合计 18,847,205 字节。每个文件的字节大小和 MD5 与 Figshare v2 匹配，SHA-256 与历史登记逐项匹配。Figshare v2 API 未列出官方 SHA-256。本次下载的官方文件编号、时刻及实际摘要见清单。许可为 CC BY 4.0，来源为 Mila / DDXPlus contributors 发布的 DDXPlus Dataset (English)。

[Figshare 英文 v2 API](https://api.figshare.com/v2/articles/22687585/versions/2) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [下载清单](restore_manifest.json) · [历史登记](../gold_dataset_admission_20261121/SHA256_MANIFEST.json)

## 实际结果

| 验收项 | 结果 |
| --- | --- |
| 官方 BASD 初始化 | 通过。以 Validate 归档顺序索引 0 定位同一病例，官方构造器加载验证归档，交互只使用该病例 |
| 两次 Reset | 通过。固定病例索引，种子依次用 1000、1001。完整向量及公开 JSON 完全相同，公开证据数量均为 1 |
| 一次 ASK | 通过。指定未公开二元证据，官方 `step` 返回阴性。该证据从未观察变为 `absent`，初始证据保留 |
| 状态变化 | 公开项 1 → 2，完整向量 1 个目标坐标变化，其他坐标 0 个。ASK 前后仍有 19 条已标注证据未公开 |
| 隐藏字段与 Gold | 通过。白名单只允许 `observed_evidence`，未问证据及 Gold、差分、严重度不进入公开 JSON |
| Standard Oracle | 通过。独立评价函数读取同一归档行的 `PATHOLOGY`，并核对 BASD 内部病种映射 |
| 可复现性 | 通过。记录数据与源码指纹、配置和运行环境。正式运行退出码为 0，stderr 为空，耗时约 55 秒 |

运行起止时刻为 2026-11-29 12:50:15–12:51:10（UTC+08:00）。精确的证据码、坐标及前后状态保存在服务器受控文件 `case-private.json`，权限为 `0600`。首次预检在读取官方规格转换后的字段名时失败，未执行 ASK。独立适配脚本改用 BASD 实际提供的 `type-donnes` 后正式验收通过，官方源码字节未改动。

[状态隔离](STATE_ISOLATION.md) · [复现脚本](ddxplus_basd_smoke_test.py) · [环境及命令](environment.txt) · [交付校验](SHA256SUMS)

## 实验边界

本次结果满足下一阶段小规模 DDXPlus 同状态三动作配对试验的接口前提。已覆盖固定病例、公开初态、一次未观察二元证据和独立 Gold 读取。其他证据类型、父子证据自动揭示和多轮策略不在本次验收范围。正式三动作价值评估仍需固定评价和成本协议，并核验模型输入边界。未运行 Qwen3-8B、Router、ATPO 树搜索、PPO、Q 数据生产或 IMCS-21，未访问 ReMeDi 数据。