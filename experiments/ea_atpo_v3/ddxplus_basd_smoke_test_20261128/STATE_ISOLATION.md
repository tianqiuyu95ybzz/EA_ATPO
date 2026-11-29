# BASD 公开状态与评价端隔离

| 官方来源 | 实际字段 | 处理方式 |
| --- | --- | --- |
| `initialize_state(indices=[i])[0]` | 初态观测向量，含公开初始证据及默认未观察值 | 仅从白名单证据区间解码公开字段 |
| `initialize_state(...)[1]` | 疾病类别索引 `self.disease` | 评价端核对官方条件映射和同一行 `PATHOLOGY` |
| `initialize_state(...)[2:4]` | 鉴别诊断的类别索引及概率 | 仅进入评价对象 |
| `initialize_state(...)[4]` | `self.disease_severity` | 仅进入评价对象 |
| 环境内部缓存和目标状态 | 尚未公开的证据及真实值 | 留在受控环境。公开状态仅接收本次查询对应的结果 |
| `step(...)` | 更新向量、奖励、终止标志 | 仅从更新向量投影允许的证据。奖励和终止标志留在控制端 |

公开对象的唯一根键为 `observed_evidence`。初态只允许公开初始证据。ASK 后白名单增加本次指定证据。每个值只能是 `present` 或 `absent`。病例索引、人口学字段和评价字段均未进入本轮公开对象。候选问题从公开证据目录选择，排除已见证据及可能触发父项自动揭示的子证据，选择时无需访问病例真实值。

复现脚本分别序列化两次初态和 ASK 后状态，再逐次核对根键及证据键集合。它检查完整向量的变化仅在目标坐标，并检查其他隐藏证据和 Gold 未出现在公开对象。Standard Oracle 独立接收 `EvaluationMetadata` 并读取同一病例的 `PATHOLOGY`。完整公开观测、确切证据码、坐标、差分、严重度和隐藏证据列表只写入权限为 `0600` 的受控文件。公开运行摘要只含验收布尔值、计数、配置和单次二元反馈类型。

后续 Base、Embedding、Router 和问题生成应各自仅接收公开对象的白名单 JSON。此次检查覆盖序列化边界和一个实际运行路径。模型端集成与其他 BASD 查询类型留待单独验收。

[官方初始化定义](https://github.com/mila-iqia/ddxplus/blob/69e8cf50a15ebb8979a57bb1f30ba5bb7f587f66/code/basd/env.py#L305-L391) · [官方 step 定义](https://github.com/mila-iqia/ddxplus/blob/69e8cf50a15ebb8979a57bb1f30ba5bb7f587f66/code/basd/env.py#L394-L420)