# EA-ATPO experiment index

Last checked: 2026-11-28. Research version labels V1/V2/V3 identify method
stages; they are not package releases or claims of clinical validation.

| Stage | Main artifacts | Evidence status | Recovery boundary |
|---|---|---|---|
| V1 joint Actor-Critic smoke | [V1 implementation](EA_ATPO_V1_IMPLEMENTATION.md), [small-scale results](EA_ATPO_V1_SMALL_SCALE_RESULTS.md), `experiments/ea_atpo_v1_smoke/` | Engineering and protocol evidence only. The 2-step/10-step smoke runs do not establish clinical utility. | Attempt09 Actor/Critic exports remain private PFS assets; they are not the model used by the V3 Chinese pilot. |
| V2 counterfactual Router | `experiments/ea_atpo_v2/router_training/`, [published results index](PUBLISHED_RESULTS_INDEX.md), [Window A recovery record](https://github.com/tianqiuyu95ybzz/EA_ATPO/tree/codex/router-training-20261120) | 50 train cases / 15 Dev cases; best Dev Accuracy/Utility 0.507/0.491. Case-clustered Utility CI versus Always ANSWER was [-0.014, 0.297]. This is model-selection evidence, not independent generalization. | Case-level Q data, embeddings, and Router checkpoints are in the controlled PFS Window A archive; do not treat them as V3 results. |
| V3 Chinese dialogue pilot | [Pilot README](experiments/ea_atpo_v3/chinese_pilot_20261121/README.md), [pilot report](experiments/ea_atpo_v3/chinese_pilot_20261121/REPORT.md), [review status](experiments/ea_atpo_v3/chinese_pilot_20261121/review_privacy_20261122/HUMAN_EVALUATION_SUMMARY.md) | 50 ReMeDi dialogues, 100 ANSWER/ASK-Replay generations. Twenty paired cases / 40 outputs are queued for human review; 0 responses scored. ASK is retrospective historical replay, not autonomous question generation. DEFER is N/A. | Raw dialogue, model outputs, review packets, and case mapping are private. The data and output hashes are checked against local manifests; content is not in GitHub. |
| V3 checkpoint lineage | [Audit report](experiments/ea_atpo_v3/atpo_checkpoint_audit_20261121/REPORT.md), [model lineage](experiments/ea_atpo_v3/atpo_checkpoint_audit_20261121/model_lineage.json) | The pilot used original Qwen3-8B at revision `b968826d9c46dd6066d109eabc6255188de91218`, without an adapter. A verified SFT+ATPO Qwen3-8B final checkpoint was not found. | Base and Attempt09 weights remain on PFS. No model weights are uploaded. |
| V3 Oracle / benchmark admission | `experiments/ea_atpo_v3/gold_oracle_audit_20261121/`, `experiments/ea_atpo_v3/gold_dataset_admission_20261121/`, [Oracle design/report](experiments/ea_atpo_v3/oracle_expert/README.md) | CPU-only audit and Dev analyses. The PFS runs 07/08 are Dev-only; no Frozen Holdout was opened. | Per-state files remain private PFS artifacts. Aggregate summaries and scripts are in GitHub. |
| Historical V2 relative Router recovery | `experiments/ea_atpo_value_router_20261105/` | Legacy exploratory code and aggregate precheck metrics are preserved separately. Case-level targets, splits, checkpoints, and service logs are excluded from GitHub. | Detailed local file classification is in the private migration inventory indexed by [PFS artifact index](PFS_ARTIFACT_INDEX.md). |
| V3 Blackwell restore | [Restore and BF16 smoke](experiments/ea_atpo_v3/blackwell_restore_20261127/REPORT.md) | Synthetic-prompt generation, embedding extraction, BF16 kernel and CPU Oracle checks. | Detailed logs, vectors and model shards stay in controlled server storage. |
| V3 Chinese synthetic diagnosis pilot | [Admission and paired replay](experiments/ea_atpo_v3/lingxi_admission_20261128/REPORT.md) | Eight validation cases served as an engineering check for label scoring and ASK replay. Same-state DEFER remains unavailable. | Only the runner and aggregates are published. |
| V3 ReMeDi label restoration | [Official annotations and replay preparation](experiments/ea_atpo_v3/remedi_label_audit_20261128/REPORT.md) | Restored 1,517 uniquely mapped dialogues and 3,506 replay windows after historical pilot exclusion. | Semantic tags and case-level replay indices remain in controlled storage. |
| V3 ReMeDi state/action preparation | [Admission and next experiment](experiments/ea_atpo_v3/remedi_state_action_20261128/ea_atpo_next_experiment_plan.md) | 4,986 two-action imitation targets, 0 paired Q targets. No inference or training. | State, replay and case-level records remain private. |
| V3 ReMeDi ASK/ANSWER validation and ATPO code audit | [Train/Dev validation](experiments/ea_atpo_v3/method_validation_20261128/remedi_ask_answer_validation.md), [tree audit](experiments/ea_atpo_v3/method_validation_20261128/atpo_tree_search_audit.md) | Bounded fixed-Base structural evaluation and read-only upstream code review. | Test stayed frozen. No Q training. |
| V3 three-action environment audit | [IMCS-21 and DDXPlus feasibility](experiments/ea_atpo_v3/three_action_environment_audit_20261128/REPORT.md) | Author-distributed patient environments identified. DDXPlus BASD is the priority for one-case interface verification. | Read-only audit. No dataset download, model runs, or training. |
| V3 DDXPlus BASD single-case smoke | [Historical restore gate](experiments/ea_atpo_v3/ddxplus_basd_smoke_test_20261128/BLOCKED_20261128.md) | Blocked before restore because the registered data files were unavailable on amax. | No data transfer or runtime test. |
| V3 DDXPlus BASD official Validate acceptance | [Single-case result](experiments/ea_atpo_v3/ddxplus_basd_smoke_test_20261128/REPORT.md) | Previous data access blocker resolved on amax. All three official v2 files verified, two identical Reset states, one isolated ASK and an independent Gold Oracle check. | CPU only. Interface ready for a separate small three-action paired pilot. |
| V3 DDXPlus three-action paired pilot | [30-case Validate report](experiments/ea_atpo_v3/ddxplus_three_action_pilot_20261129/REPORT.md) | 30/30 same-state pairs passed. ANSWER 7/30, ASK 6/30, Standard Oracle 30/30. | One standalone binary ASK per case. No training or tree search. |
| V3 DDXPlus single-layer ATPO integration | [Tree validation](experiments/ea_atpo_v3/ddxplus_atpo_tree_integration_20261129/REPORT.md) | 30/30 native ATPO trees completed; 90/90 root action values matched the paired pilot. Offline winners ANSWER 7, ASK 1, DEFER 22. | One ASK transition, native backup, no training. |
| V3 DDXPlus public-state ASK | [One-step policy validation](experiments/ea_atpo_v3/ddxplus_public_state_ask_20261129/REPORT.md) | 30-case engineering gate passed. Independent 100 cases: ANSWER 14, Fixed-ASK 9, new ASK 10 correct. Neither ASK corrected a wrong direct answer. | Native one-step ATPO pairing. No training or multi-round search. |
| V3 DDXPlus Base information diagnosis | [Diagnosis report](experiments/ea_atpo_v3/base_information_diagnosis_20261129/REPORT.md) | Stored Validate parsing and prompts match. Train 30: initial 2, one ASK 1, full recorded evidence 13 correct. | Paired frozen Base diagnostic only. |

## Result terminology

- **Engineering check:** format, environment, checkpoint-load, or protocol test;
  not an accuracy or clinical quality result.
- **Exploratory / development result:** used during method or checkpoint
  selection; cannot support an independent generalization claim.
- **Independent evaluation:** only use this label when the case-level split was
  frozen before method selection and never used for training or tuning.
- **N/A:** the outcome was not evaluated. It is not zero and must not be
  converted into a score.

The 400-case Frozen Holdout remains sealed. Human evaluation remains pending.
