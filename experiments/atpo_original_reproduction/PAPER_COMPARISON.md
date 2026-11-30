# 论文对照

ICLR 2026 论文 Table 1 的 Qwen3-8B 最终准确率均值（%）。

| 论文条件 | MedicalExam | MedQA | MedMCQA |
| --- | ---: | ---: | ---: |
| Direct | 52.40 | 45.22 | 46.16 |
| SFT | 55.87 | 53.75 | 46.87 |
| ATPO U1+U2 | 65.87 | 64.07 | 53.66 |

论文以五次运行报告均值和标准差。当前复现没有相同协议的结果，因此不计算性能差距。运行证据仅支持原 Trainer 在适配环境中的一步 SFT 工程路径可执行。[论文表 1](https://openreview.net/pdf?id=2bv3B8B9bl)
