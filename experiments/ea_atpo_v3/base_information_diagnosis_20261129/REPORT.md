# Base 诊断与信息利用能力核验

**本轮判断为情况 B。** 对同一 30 个 DDXPlus Train 病例，充分证据让冻结 Qwen3-8B 从 2/30 提高到 13/30，净增 36.67 个百分点。11 个病例由错转对，没有由对转错。双侧精确 McNemar `p=0.00098`。一次既有策略 ASK 为 1/30，0 次纠错、1 次破坏。

现有 Validate 的 14/100 已用保存的原始输出独立复算，未发现影响得分的解析、标签映射或 Prompt 错误。300 条输出的 Prompt 哈希均匹配，可见初始证据保留，200 条 ASK 反馈的正负极性及文本拼接均匹配。初始诊断有 7 条输出未满足精确标签格式，未找到可确认因评价器失误被错扣的病例。充分证据新增的 11 个正确病例中，有 10 个原先已能输出合法标签，说明效果主要来自诊断预测变化。

冻结 Base 在本任务中能够利用更丰富的病例证据。其充分证据准确率仍为 43.33%，模型和闭集任务适配仍有明显余量。结果不足以把单次 ASK 无效归因于 Base 完全无法利用患者信息，也无法区分主要收益来自证据数量、证据类型还是题目与病例的契合度。近期优先诊断现有 ASK 能否取得能改变结论的信息，暂不把更换 Base 作为第一步。[解析审计](PARSING_AUDIT.md) · [Prompt 审计](PROMPT_AUDIT.md) · [配对结果](INFORMATION_UTILIZATION.md) · [下一阶段](NEXT_STEP.md)

未重跑已保存 100 例，未读取 Test，未训练，未开展多轮 ASK 或扩大树搜索。首次 Train 命令所用参数拼法与脚本不匹配，修正命令后执行唯一一次 90 条新诊断。逐病例 CSV 从本次受控结果生成，无需再次推理。

## 复现

`PROJECT` 固定到 `9657406e073e4f420ea5dcb502cd43a180ca97a7`，`EXP` 指向本目录。复用 63 的 `atpo-cu130` Python、官方 BASD 源码和已核验 Qwen3-8B。设定 `DDX_DATA`、`BASE_MODEL`、`BASD_SOURCE`、`TRAIN_ZIP`，以及前轮受控的 `SAVED_EVALUATION` 和 `EARLIER_COHORT`。后者为 30 例旧 ATPO 工程定位表。私有目录和汇总目录应为新建的受控目录并位于 Git 工作树之外。

```bash
umask 077
mkdir -m 700 "$PRIVATE" "$PUBLISH"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
shared=(--project "$PROJECT" --data "$DDX_DATA" --model "$BASE_MODEL"
        --publish "$PUBLISH" --config "$EXP/config.yaml" --saved "$SAVED_EVALUATION")
CUDA_VISIBLE_DEVICES='' "$PY" "$EXP/run_diagnosis.py" audit "${shared[@]}"
CUDA_VISIBLE_DEVICES=0 "$PY" "$EXP/run_diagnosis.py" train "${shared[@]}" \
  --private "$PRIVATE" --basd "$BASD_SOURCE" --train "$TRAIN_ZIP" \
  --earlier_cohort "$EARLIER_COHORT"
```
