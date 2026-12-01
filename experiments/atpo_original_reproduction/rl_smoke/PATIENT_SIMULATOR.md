# 患者与问题 verifier 服务

**已执行。** amax 在 GPU 0 上提供一个受认证的 loopback SGLang 0.5.12 服务，加载固定的原始 Qwen3-8B（revision `b968826d9c46dd6066d109eabc6255188de91218`）。论文公开的患者模型族为 Qwen3-8B，发布源码使用同一个内部服务别名调用患者和 verifier。服务端权重的精确内部版本未核实。本次为替代部署。既有 vLLM 环境的 PyTorch 是 2.7.1+cu126，支持列表中最高为 sm_90。尝试复用其他现存端口未发现兼容的已授权 completion 服务。[论文第 4 节及附录 A.8](https://openreview.net/pdf?id=2bv3B8B9bl)

原端点接收预渲染 prompt 和自定义 JSON envelope，并从 `choices[0].message.content` 取回文本。原请求重试 5 次，间隔 1 秒。适配器只把这套预渲染 prompt 和生成参数封装为 loopback `/v1/completions`，从 `choices[0].text` 取值，设置 45 秒请求超时并保留同等重试默认值。服务最大运行并发为 4。患者端使用病例原有 atomic facts，verifier 使用问句与已有对话；Gold 字段只保留给评价路径。凭据从权限受控的本地文件读取。

正式 SFT Actor 在官方 RL Train 前 4 条病例上实际产生 12 个 ASK。12 个问题获得了非空患者回复及合法 verifier 标签，12 份回复均经官方序列化进入下一轮 Actor token。4 个病例连续完成 3 次问询，随后在 Smoke 定义的第 4 个 assistant 回合按原终止条件停下。单独的合成传输故障测试通过 4 项，覆盖空文本、不合规 JSON、HTTP 503 和超时，并用并发请求验证重试。故障夹具只测试传输错误，真实问询使用实际模型回复。尚未做患者回复事实一致率审计。

首次启动失败原因是进程 `PATH` 内缺少环境现有的 `ninja`，补全既有环境和 CUDA 13 路径后正常启动。服务代码与训练运行权重由各自独立的路径加载。[原 API 客户端](https://github.com/Quark-Medical/ATPO/blob/25af83688c06917f94245a4db06be7d0924c090c/codes/recipe/atpo/api_request_async.py) · [原患者及 verifier 调用](https://github.com/Quark-Medical/ATPO/blob/25af83688c06917f94245a4db06be7d0924c090c/codes/recipe/atpo/user_assistant_agent_loop.py)
