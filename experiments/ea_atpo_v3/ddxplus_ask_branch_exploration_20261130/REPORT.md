# DDXPlus 单步 ASK 候选分支价值探索

**本轮符合情况 A。** 对 30 个新 Train 病例，当前 Top-1 没有纠错。固定的六候选集合中，有 4 例可由其他候选纠错，占全体 13.33%，占初始错误病例的 16.00%。这里观察到的是当前候选空间里的事后排序信号，能否通过公开状态稳定预测仍待验证。

| 分支 | 准确率 | 相对 ANSWER 纠错 / 破坏 | 平均 Utility | 相对 ANSWER | 相对 DEFER |
| --- | ---: | ---: | ---: | ---: | ---: |
| ANSWER | 5/30（16.67%） | — | 0.1667 | 0 | −0.6333 |
| Top-1 ASK（可执行策略） | 3/30（10.00%） | 0 / 2 | 0.0500 | −0.1167 | −0.7500 |
| HINDSIGHT_BEST_OF_K_UPPER_BOUND | 9/30（30.00%） | 4 / 0 | 0.2500 | +0.0833 | −0.5500 |
| DEFER（Standard Oracle） | 30/30（100%） | — | 0.8000 | +0.6333 | 0 |

以上成本每个已选的一步 ASK 计 0.05。Best-of-K 是先离线试完六个独立分支，再按 Gold 比较；它体现的是事先知道该选哪一条时的一步价值。实际同时问六条将产生不同信息与成本，本轮没有执行这种部署策略。Top-1 在 3 例里比 DEFER 高，但直接 ANSWER 都已正确。Best-of-K 在 9 例比 DEFER 高，其中 4 例的 ANSWER 错、ASK 动作类别严格最优。按具体树边计，这 4 例中仅 1 例恰有一条唯一最优 ASK 边，另 3 例有多条 ASK 边并列。

| 原排序位置 | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 正确分支数 | 3 | 4 | 7 | 7 | 5 | 5 |
| 初始错时的正确分支数 | 0 | 1 | 3 | 2 | 2 | 2 |
| 最早纠错位置的病例数 | 0 | 1 | 3 | 0 | 0 | 0 |
| 阳性反馈数 | 7 | 11 | 3 | 3 | 3 | 4 |
| 阴性反馈数 | 23 | 19 | 27 | 27 | 27 | 26 |

同一病例可能有多个正确候选。全体 180 个 ASK 共 31 次阳性、149 次阴性。21/30 例的候选同时包含两种反馈极性，28/30 例产生了不同诊断结果。第 2 位阳性最多，第 3 位贡献 3 个最早纠错，阳性数量与纠错位置没有简单的一一对应关系。

## 验收及判断

30 例各有 6 个合法候选。4 例 Top-1 使用原 Fixed-ASK 回退。180 次分支 Reset、单项反馈和 ASK 回传均通过，30 个根节点价值均与子边备份均值一致。运行共 210 次新诊断，复用既有模型和推理设置，旧输出缓存调用次数为 0。GPU 0 的 PyTorch 峰值分配 15,732 MiB。首次运行在模型调用前发现 Train 加载适配层缺少 Question 元数据映射，补齐后在完全相同的冻结队列上执行。旧策略、源码与成本保持原样。

4 个可纠错病例支持继续验证公开状态驱动的候选排序。样本小，且候选来自有限的二元 Schema。当前 Top-1 的实际效用低于直接 ANSWER。先复现同一 K 下的收益，并检验公开特征能否挑出有用候选，再决定是否训练选择器。本轮按固定 30 例结束。

[候选汇总](candidate_branch_summary.json) · [回传检查](value_backup_checks.json) · [后续建议](NEXT_STEP.md)

## 固定协议与复现

本轮固定种子 `2026113001`。官方英文 v2 Train 中从 512 个候补行号按种子顺序接收前 30 个符合预先规定的去重条件的病例。与前一轮 30 例诊断和 60 例预算实验的 Train 行号不重叠。另与此前已用的 180 条 Validate 行做临床指纹和近重复比较。近重复定义为初始证据相同，且已记录证据集合 Jaccard ≥0.90。病例选择不使用疾病标签、推理结果或问询反馈。本数据缺少真实患者标识，独立性结论限于已知记录及声明的近重复检查。

从同一公开初态，以原 MembershipBalance 的 `k(n−k)`、哈希并列规则和 Fixed-ASK 回退完整排序，截取前 6 个合法的独立二元问题。第一名逐例与旧策略直接调用的选择核对一致。排序仅用 205 项 BASD 独立二元动作的候选域、已公开证据、官方疾病关联元数据和旧种子。所有候选在任何患者反馈前冻结。候选顺序及公开输入留在受控日志。

每例原生 ATPO Root 展开 ANSWER、最多 6 个 ASK 兄弟节点及 DEFER。每个 ASK 在相同病例初态独立 Reset 后查询一次，并在自己的中间公开节点上继续一个终止 ANSWER。使用固定的原始 `TreeSearchRunner` 节点、分支调度、终止和自底向上备份，无价值剪枝。BASD 和 ATPO 源码经过既有指纹校验。每个分支使用既有冻结 Qwen3-8B、Prompt、49 类菜单、BF16、batch size 1、贪心、关闭 thinking、最多 24 个生成 token。Gold 只通过终点评价使用，评分不参与候选排序或推理。γ=1，成本 ANSWER 0、ASK 0.05、DEFER 0.20。

将 `PROJECT` 固定至 `0f40adf6015a6f8a265706d6f0d91abd4672987e`，`EXP` 指向本目录，`PY` 使用 amax 上核验的 `atpo-cu130`。使用既往已校验的官方数据、BASD、ATPO 及 Base 模型。分别设置 `PRIOR_DIAGNOSIS` 为 30 例旧 Train 定位表、`PRIOR_BUDGET` 为 60 例旧 Train 定位表、`PRIOR_VALIDATE` 为带 30 与 100 例定位的公开策略试验受控 cohort JSON。输出目录位于 Git 工作树之外。

```bash
umask 077
mkdir -m 700 "$PRIVATE" "$PUBLISH"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
CUDA_VISIBLE_DEVICES=0 timeout 540 "$PY" -u "$EXP/run_branch_exploration.py" \
  --project "$PROJECT" --data "$DDX_DATA" --basd "$BASD_SOURCE" --atpo "$ATPO_SOURCE" \
  --model "$BASE_MODEL" --train "$TRAIN_ZIP" --prior-diagnosis "$PRIOR_DIAGNOSIS" \
  --prior-budget "$PRIOR_BUDGET" --prior-validate "$PRIOR_VALIDATE" \
  --config "$EXP/config.yaml" --private "$PRIVATE" --publish "$PUBLISH"
```

[原始 ATPO 搜索](https://github.com/Quark-Medical/ATPO/blob/25af83688c06917f94245a4db06be7d0924c090c/codes/recipe/atpo/user_assistant_agent_loop.py#L236-L497) · [公开排序](../ddxplus_public_state_ask_20261129/ask_policy.py) · [前序预算试验](../ddxplus_information_budget_20261129/REPORT.md)
