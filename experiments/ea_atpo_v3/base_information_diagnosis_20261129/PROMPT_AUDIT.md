# Validate 公开状态与 Prompt 审计

对 100 例各重建初始、Fixed-ASK 后和公开策略 ASK 后的 Prompt。来源是官方 Validate 行、公开证据元数据和原模板。将重建的字符串 SHA-256 与 300 条实际推理记录保存的 Prompt 哈希逐项比较，再离线用原 tokenizer 和 chat template 计算长度。无模型解码。

| 检查 | 初始 | Fixed-ASK 后 | 公开策略 ASK 后 |
| --- | ---: | ---: | ---: |
| 哈希不匹配 | 0 | 0 | 0 |
| 公开状态结构、初始项或新增项不一致 | 0 | 0 | 0 |
| 阳性反馈 | — | 5 | 25 |
| 阴性反馈 | — | 95 | 75 |
| 反馈与官方病例记录不一致 | — | 0 | 0 |
| 最大 Prompt token 数 | 332 | 350 | 348 |
| 拼接异常或超上下文预算 | 0 | 0 | 0 |

BASD 返回的 `present` 与 `absent` 分别按原模板渲染为 `Yes` 与 `No`，保留初始公开项，且只增加被询问证据。两组 ASK 使用同一候选菜单和初态诊断。chat template 保留整个用户 Prompt，模型上下文上限 40,960 token，生成预算 24。未发现反馈遗漏、极性反转、字段拼接或输入截断。100 例中受已确认 Prompt 缺陷影响的病例数为 0。

该检查证明反馈进入了模型输入。它无法直接测量模型是否依照反馈改变了诊断推理。统一闭集 prompt 的任务适配度仍由配对实验判断。

[原推理和渲染代码](../ddxplus_atpo_tree_integration_20261129/run_tree.py) · [公开策略验证](../ddxplus_public_state_ask_20261129/REPORT.md)
