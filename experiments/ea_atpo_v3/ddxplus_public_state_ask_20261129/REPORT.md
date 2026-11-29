# DDXPlus 公开状态驱动的一步 ASK 验证

**结果：新策略多保住了 1 个 Base 正确答案，但在 100 个独立病例中没有纠正任何 Base 错误。** 两种 ASK 都未产生事后唯一最优动作。现有结果支持继续研究一步选问，暂不进入多轮搜索。

## 100 例独立评价

| 动作 | 正确数 | Accuracy | 成本 | 平均 Utility |
| --- | ---: | ---: | ---: | ---: |
| ANSWER | 14/100 | 14% | 0.00 | 0.14 |
| Fixed-ASK | 9/100 | 9% | 0.05 | 0.04 |
| 新 ASK | 10/100 | 10% | 0.05 | 0.05 |
| DEFER（Standard Oracle） | 100/100 | 100% | 0.20 | 0.80 |

### 配对结果

| 对照 | 错 → 对 | 对 → 错 | 对 → 对 | 错 → 错 | 净准确率变化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ANSWER → Fixed-ASK | 0 | 5 | 9 | 86 | −5 个百分点 |
| ANSWER → 新 ASK | 0 | 4 | 10 | 86 | −4 个百分点 |
| Fixed-ASK → 新 ASK | 1 | 0 | 9 | 90 | +1 个百分点 |

相对 Fixed-ASK，新策略只赢 1 个配对病例，平均 Utility 增加 0.01。相对直接 ANSWER，平均差距从 −0.10 缩至 −0.09，仍为负。新 ASK 在 10 例中 Q 高于 DEFER，Fixed-ASK 有 9 例。这些病例的直接 ANSWER 全部正确，Q 为 1，高于询问后 Q 的 0.95。新 ASK 相对 DEFER 的平均 Utility 差为 −0.75，Fixed-ASK 为 −0.76。

| ASK 策略 | ANSWER 唯一最优 | ASK 唯一最优 | DEFER 唯一最优 |
| --- | ---: | ---: | ---: |
| Fixed-ASK | 14 | 0 | 86 |
| 新 ASK | 14 | 0 | 86 |

无并列。新策略新增 ASK 唯一最优为 0，失去原 ASK 唯一最优为 0。DEFER 借助离线 Gold 达到理想上界，事后最优分布不表示在线策略已能区分这些病例。

### 提问和反馈

| 指标 | Fixed-ASK | 新 ASK |
| --- | ---: | ---: |
| 二元症状问题 | 66 | 47 |
| 二元病史或风险问题 | 34 | 53 |
| 不同证据码 | 42 | 36 |
| 阳性反馈 | 5 | 25 |
| 阴性反馈 | 95 | 75 |
| ASK 后无效诊断输出 | 7 | 3 |

两策略同题 13/100。这 13 例均只有一个公开候选疾病，新策略执行预先约定的 Fixed-ASK 回退。公开候选数 1、2–5、6–49 的样本数分别为 13、28、59，各组均没有 ASK 唯一最优病例。按公开目标证据类型分组也没有正例。因此没有可用于判断 ASK 最优是否集中、或能否被公开特征预测的正例。相对固定策略的净收益来自一个病例。

元数据图只描述疾病与证据的关联，策略并不知道具有这项关联的病例会以多高概率回答阳性，也未估计回答如何改变 Base 的最终诊断。本轮多获得 20 次阳性反馈，但未产生额外纠错。由此可以区分两个问题：找出容易获得病例信息的证据，以及找出会改善冻结 Base 诊断的证据。本轮没有区分是问题内容对 Base 决策无帮助，还是 Base 未有效使用这些反馈。

## 执行与隔离验收

工程回归 30/30，Fixed-ASK 的 90/90 个旧 Q、两条诊断输出和公开状态逐例吻合。独立评价 100/100，共 200 棵原始 ATPO 树和 200 次 BASD 问询，所有状态及回传断言通过。依靠当例公开状态缓存，共执行 287 次独立评价 Base 解码，113 次缓存命中。拒绝在选问输入中混入 `PATHOLOGY`、隐藏证据、差分或反馈字段。第一次工程运行因分组配置传递错误停止。修复后沿用完全相同的策略、成本、种子及核对为相同的病例索引，之后才运行独立评价。

在 amax GPU 0 完成。CUDA 13.0、PyTorch 2.11.0+cu130、Transformers 5.6.0。模型加载前约有 79.1 GiB 空闲，PyTorch 峰值分配 15,734 MiB。逐病例结果与完整模型输出留在 amax 受控目录，发布物为脱敏聚合。运行未读取 Test，未训练或启动多轮搜索。

[完整指标](paired_metrics.json) · [隔离断言结果](state_isolation_checks.json) · [下一阶段判断](NEXT_STEP.md)

## 预先固定的设计

从官方英文 v2 Validate 的行号空间均匀无放回抽样，种子 `2026112901`。排除上一轮 30 个固定行号和历史原型使用的前 50 行，包含此前接口 smoke 的第 0 行。只用行号和总行数抽样。在评分前保存冻结病例表，不按 Gold、模型结果或问询成功率筛选。原 30 例只作工程回归，达到固定策略 90/90 个 Q、两个 Base 预测、目标和状态的逐例一致后才进入 100 例评价。

官方 `release_conditions.json` 列出 49 种疾病的 `symptoms` 和 `antecedents`。888 个关联条目为空对象，只有集合成员关系。新策略把与当前所有公开阳性证据有关联的疾病作为候选集。对每个未知证据，计算候选总数 `n` 和有关联的候选数 `k`，最大化 `k(n−k)`。并列用固定哈希排序。无正区分度时沿用原 Fixed-ASK。该分数表示元数据关联划分的均衡程度。病例证据出现概率、Base 诊断概率和收益均未作为打分输入。Fixed-ASK 仍通过上一轮的 `Environment.target` 在未知独立二元证据中以固定种子和公开初态做哈希排序。

候选动作全集来自 BASD 官方证据索引和父子关系索引，包括 205 个不联动的二元症状和病史。问题策略只接受 `observed_evidence` 及锁定的公开图。评价使用 Gold，正式 ASK 回调每棵树只读所询问证据。公开状态中的症状及病史文本由上一轮 Base prompt 规则渲染。无 Embedding 输入。

每例各运行一棵 Fixed-ASK 树和一棵新策略树，均由原始 ATPO 节点、前沿、终止和备份逻辑执行。ASK 调用官方 BASD 更新为公开中间状态，再展开 ANSWER。两棵树各自 Reset、查询。两策略使用同一冻结原版 Qwen3-8B、49 类菜单、BF16、batch size 1、关闭 thinking、贪心及最多 24 新 token。每例用严格限定于相同公开投影的临时代码缓存共享相同初态诊断，问题和更新相同也复用同一推理结果。此前执行的缓存或模型输出不被本轮推理阶段加载。首次访问重新解码，精确标签无法解析时计错。ANSWER、ASK、DEFER 成本依次为 0、0.05、0.20，`γ=1`。每病例预测、Gold、具体目标及完整树留在受控目录。

[官方疾病关联说明](https://github.com/mila-iqia/ddxplus#pathology-description) · [官方数据发布](https://api.figshare.com/v2/articles/22687585/versions/2) · [前序 ATPO 接入与源码版本](../ddxplus_atpo_tree_integration_20261129/REPORT.md)

## 复现

`PROJECT` 指向 amax 上锁定的 `9a1325002c08499c110bb2fab3737839cbb84b4e`。复用上一轮固定的官方数据、BASD、ATPO、原版 Qwen3-8B 和 Python 环境。分别设置 `DDX_DATA`、`BASD_SOURCE`、`ATPO_SOURCE`、`BASE_MODEL` 及 `PY`。用上轮受控两列定位表作为 `COHORT`，上一轮原独立配对 CSV 作为 `PRIOR`。后者只在回归树完成后用于比对。新建 Git 工作树以外的两个独立输出目录，新实验目录设为 `EXP`。

```bash
umask 077
mkdir -m 700 "$PRIVATE" "$PUBLISH"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
CUDA_VISIBLE_DEVICES=0 timeout 720 "$PY" -u "$EXP/run_experiment.py" \
  --project "$PROJECT" --data "$DDX_DATA" --basd "$BASD_SOURCE" --atpo "$ATPO_SOURCE" \
  --model "$BASE_MODEL" --private "$PRIVATE" --publish "$PUBLISH" --prior "$PRIOR" \
  --cohort "$COHORT" --config "$EXP/config.yaml"
```
