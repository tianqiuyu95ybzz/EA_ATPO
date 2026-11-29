# ATPO 单层三动作树搜索最小整合

## 执行协议

在 amax 的独立工作树检出配对试验提交 `32071569475423aaa90eed58919bd54278fdabe5`。沿用上一轮 30 个 Validate 行索引及顺序。树搜索只读取单独导出的病例定位表，前次预测、状态哈希和 Utility 在所有树完成后才加载用于对照。数据、BASD、ATPO 和模型文件均按固定 SHA-256 核验。

官方 `TreeNode` 从固定版本文件直接导入。启动器从校验后的上游源文件原样加载 `TreeSearchRunner` 和 `should_continue` 定义，复用 `run`、异步候选展开和患者反馈挂接、终止识别、前沿更新、访问计数及自底向上备份。其余上游模块依赖于在线服务和训练框架。适配层提供本地 Qwen3-8B 候选、官方 BASD 患者反馈和 DDXPlus 计分。跳过依赖 Critic 的训练优势计算，关闭 Critic 和价值剪枝。上游文件字节保持原样。

每个 Root 一次获得固定的三个候选。ANSWER 和 DEFER 直接终止。ASK 查询同一病例一个独立二元证据，把新增公开观测追加到非终止 ASK 节点，再让原始 runner 展开一个终止 ANSWER 子节点。Root 的三个动作位置固定，询问目标沿用固定种子和公开状态驱动的排序。终止判断沿用原始 ATPO，将诊断与 Oracle 动作映射为 `Final Answer:` 事件。模型依然使用上一轮统一 prompt、标签映射和 BF16 贪心解码。

奖励账本分开记录质量和成本。ASK 中间边即时奖励为 −0.05，没有终局质量。后续 ANSWER 终点产生 0 或 1 的质量。DEFER 终点质量为 1、成本为 0.20。上游直接使用净边奖励，`γ = 1`。根动作价值从回传后的 `r + γV(s')` 读取。根状态值是三条边的均值，三动作最优统计使用各边 Q。

公开消息只容纳 `observed_evidence` 的白名单投影和固定动作标记。模型只读取当前投影和公共候选诊断列表。Gold 在独立终点评价时读取，可用于离线教师质量，部署时不可见。完整节点、模型输出、状态和逐样本差异留在受控目录。

[原始节点](https://github.com/Quark-Medical/ATPO/blob/25af83688c06917f94245a4db06be7d0924c090c/codes/recipe/atpo/tree_search_manager.py) · [原始终止与树生命周期](https://github.com/Quark-Medical/ATPO/blob/25af83688c06917f94245a4db06be7d0924c090c/codes/recipe/atpo/user_assistant_agent_loop.py#L196-L375) · [原始回传](https://github.com/Quark-Medical/ATPO/blob/25af83688c06917f94245a4db06be7d0924c090c/codes/recipe/atpo/user_assistant_agent_loop.py#L419-L497) · [前序配对实验](../ddxplus_three_action_pilot_20261129/REPORT.md)

## 验收结果

**30/30 棵树完成，90/90 个根动作价值与上一轮独立 Utility 一致。** 最大绝对差为 0，验收容差为 `1e-9`。本轮重新执行 60 次 Base 解码和 30 次 BASD 问询。两种诊断分别有 0 个预测差异，30 例的公开初态、ASK 目标、反馈和更新后状态均与上一轮一致。

每例包含 1 个根节点、1 个非终止 ASK 节点和 3 个终止节点，共 150 个节点。自动断言检查了父子关系、终止与前沿清空、访问计数、ASK 公开状态更新、质量和成本及原始备份结果。另从私有树记录独立核对了 30 棵树的拓扑及 ASK 的延迟终局质量。运行退出码为 0。

| 动作 | 根边 Q 值分布 | 平均 Q | 事后唯一最优 |
| --- | --- | ---: | ---: |
| ANSWER | 0.00 × 23，1.00 × 7 | 0.2333 | 7 |
| ASK | −0.05 × 24，0.95 × 6 | 0.1500 | 1 |
| DEFER | 0.80 × 30 | 0.8000 | 22 |

无最优并列。ASK 唯一纠错例的 Q 为 0.95，高于 DEFER 的 0.80，因此 ASK 纠错却被 DEFER 严格支配的数量为 **0**。按固定成本，凡 ANSWER 错且 ASK 后正确，ASK 都会是事后最优。ASK 后仍错时，它低于 DEFER。两者均正确时，ANSWER 可省掉问询成本。

## 研究判断

本轮观察到一个 ASK 优势病例，说明这套成本配置容许 ASK 胜出。ASK 仅占事后唯一最优动作的 1/30，平均 Q 也低于 ANSWER，当前样本没有足够证据表明 Router 能从公开状态稳定识别 ASK 优势。若直接蒸馏这批教师标签，29/30 个目标为 ANSWER 或 DEFER，存在动作偏斜风险。DEFER 的恒定 0.80 来自 Gold Oracle，不能外推为真实专家的收益。

暂不进入多轮 ASK。下一阶段更值得先锁定一个仅用公开状态、以诊断判别信息为目标的一步 ASK 策略，在预先固定的同状态评价协议下核查纠错、破坏及成本后的收益，再决定多轮接入。此次没有扩病例、改成本、增加剪枝或启动训练。

[结构与回传对照](value_checks.json) · [三动作分布](action_distribution.json) · [运行汇总](runtime.json) · [复现环境](environment.md)
