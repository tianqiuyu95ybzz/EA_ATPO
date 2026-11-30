# 原始 ATPO 多 Microbatch 梯度累积验收

**本轮 GPU 验收受现有计算任务阻塞。** 2、8、64 microbatch 的 Qwen3-8B 双卡试验均未启动。未重新运行已通过的 checkpoint 验证，未启动正式 SFT、PPO 或患者服务，也未建立后台等待。

## 原版 Trainer 的实现

项目分支基线为 `def693af6357cfeaf71b642fe453db0c041f04be`。amax 上的官方 ATPO 独立检出固定在 `25af83688c06917f94245a4db06be7d0924c090c`，工作树干净。原 Trainer Git blob 为 `9e65fe6be6a107512d9f05d17c5b820b5291678b`。本轮使用既有 PyTorch 2.11.0+cu130 环境，无依赖变更。

| 检查项 | 结论 |
| --- | --- |
| World size 与 microbatch | 候选两秩、SP=1、每卡 microbatch 1。配置的全局 batch 128 经 Trainer 按 DP=2 归一化为每秩 64，原循环会分成 64 次 forward/backward。当前 VeRL 没有另一个独立的 accumulation steps 参数 |
| FSDP1 同步 | 原循环没有 `no_sync()`，每批走原生梯度同步。PyTorch 2.11 明确指出 CPU offload 下这种写法会用新归约梯度替换旧值。关闭 offload 消除这项已知限制，实际 Blackwell/FSDP1 的多批结果仍待实测 |
| Loss 缩放 | `_compute_loss_and_backward` 调用 `loss.backward()` 后返回。外层除以 microbatch 数只用于记录平均 loss，反传之前没有执行该除法 |
| 裁剪和更新 | 经过所有 microbatch 后只调用一次梯度裁剪。梯度有限时执行一次原生 AdamW 更新 |
| Scheduler | 每次 `training_step` 末尾调用一次。原生非有限梯度分支跳过 optimizer，scheduler 仍前进。现有复现 launcher 的有限梯度断言可在这种情形退出，尚未实测长程恢复 |

这些行为来自固定的发布代码。作者用于获得论文结果的 microbatch 大小和累积归一化细节未公开。当前的损失缩放需要在正式配置锁定前确认，不能从平均 loss 日志推断梯度也是平均值。[原版 VeRL Trainer](https://github.com/Quark-Medical/ATPO/blob/25af83688c06917f94245a4db06be7d0924c090c/codes/verl/trainer/fsdp_sft_trainer.py#L436-L513) · [PyTorch 2.11 FSDP 定义](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/distributed/fsdp/fully_sharded_data_parallel.py#L198-L218) · [作者确认的 SFT 入口及 batch](https://github.com/Quark-Medical/ATPO/issues/5)

## 本轮可执行证据

从已核对的上游 blob 原样加载 `training_step`，在 CPU 上以一个标量参数、等权 MSE 子批、真实 AdamW、真实 LR scheduler 和裁剪接口替身运行。每个子批独立反传。把原版循环的裁剪前梯度与同一标量参数、同一批数据一次性求平均损失反传的梯度比较。这隔离了调用顺序和除法时点，未执行 FSDP、CUDA 或真实模型。

| 阶段 | 每秩 Microbatch 目标 | 双卡有效 batch 目标 | CPU 原循环中裁剪前梯度 / 合批均值梯度 | 真实 GPU 验收 |
| --- | ---: | ---: | ---: | --- |
| A | 2 | 4 | 2× | 未启动 |
| B | 8 | 16 | 8× | 未启动 |
| C | 64 | 128 | 64× | 未启动 |

三个 CPU 探针的 loss 均有限，日志 loss 等于合批均值。均在全部反传后裁剪，并分别执行一次 AdamW 和一次 scheduler 更新，标量参数均变化。因 clipping 与 AdamW 会影响最终更新，梯度范数的比值不能直接解释为训练参数变化幅度的比值。CPU 探针不提供正式 GPU 显存峰值、计算图持有或通信结论。

```bash
CUDA_VISIBLE_DEVICES='' "$PY" audit_native_sft_accumulation.py \
  "$UPSTREAM/codes/verl/trainer/fsdp_sft_trainer.py"
```

[CPU 实测输出](sft_accumulation_cpu_probe.json) · [GPU 资源采样](sft_accumulation_gpu_admission.csv) · [候选配置和阶段矩阵](sft_accumulation_plan.yaml)
