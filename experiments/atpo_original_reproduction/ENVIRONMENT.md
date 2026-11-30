# 运行环境

63（amax）有两张 RTX PRO 6000 Blackwell Server Edition，计算能力 12.0，驱动 580.95.05。启动前每卡约 80,075 MiB 空闲，已有长驻计算进程，利用率在检查间波动，另有双卡 96–100% 的观测。所有任务均保持运行。

| 环境 | 检查结果 |
| --- | --- |
| 历史 atpo | PyTorch 2.7.1+cu126、Transformers 4.54.1、NCCL 实际 2.26.2。当前 PyTorch 编译架构未包含 sm_120，BF16 kernel 实测报 no kernel image。vLLM 包登记为 0.21.0，本轮未证明兼容 |
| atpo-cu130 | Python 3.11.15、PyTorch 2.11.0+cu130、CUDA 13.0、NCCL 2.28.9、Transformers 5.6.0、Ray 2.47.1、SGLang 0.5.12。未安装 vLLM 或 FlashAttention 独立包。双秩 NCCL SFT 实测运行 |
| 原始 VeRL | 官方 ATPO 发布树的 SFT Trainer 在 CUDA 13 环境导入成功，其 Git blob `9e65fe6be6a107512d9f05d17c5b820b5291678b` 与作者推荐基准的对应文件一致 |

官方 requirements 同时固定两个不同的 aiohttp 版本，并固定旧 PyTorch。未用它覆盖现有环境。实际执行通过独立启动脚本落在锁定的 ATPO 源码工作树上，未修改 Conda 环境、ATPO 或 V3 实现。SFT 使用 PyTorch SDPA、FSDP1 CPU offload、BF16 与每进程 28 GiB GPU allocator 上限。两秩每秩 microbatch 1。官方 RL 8 GPU 配置和服务端不能直接视为两卡兼容。
