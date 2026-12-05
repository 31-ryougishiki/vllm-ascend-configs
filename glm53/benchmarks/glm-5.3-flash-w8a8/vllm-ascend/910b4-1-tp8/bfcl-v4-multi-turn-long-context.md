# GLM-5.3-Flash W8A8 在 vLLM-Ascend 上的 BFCL V4 多轮长上下文性能

ModelSphere 在单机 8 卡昇腾 910B4-1 上测试了基线和优化配置。两者都在题目并发数为 2 时满足全部门槛。此时总吞吐量从 **38,580 增至 45,121 token/分钟（+17.0%）**，每小时通过题数从 **19 增至 25**，准确率从 **48% 升至 54%**。[微信原文，2026-12-04](https://mp.weixin.qq.com/s/Uyk_QjKg3jL1e7UXeklieg) · [ModelSphere 完整实测报告](https://github.com/modelsphere/model-catalog/blob/4950ea10112f74eacfc563679e407ef24be87739/models/glm-5.3-flash-w8a8/glm-5.3-flash-ascend-910b4-1-report.html)

## 测试条件

| 项目 | 配置 |
|---|---|
| 模型与权重 | `Eco-Tech/GLM-5.3-Flash-w8a8`，W8A8 量化 |
| 推理框架 | vLLM-Ascend，两套配置使用同一镜像 `quay.io/ascend/vllm-ascend@sha256:7859b75177884252d2b703eff727831ccab4e33a8bde0a9b4ac7563facc98b33` |
| 硬件与并行方式 | 单机 8 × 昇腾 910B4-1，TP=8、DP=1，启用专家并行。[910B4 硬件规格](../../../../../hardware/ascend-910b4/README.md) |
| 工作负载 | BFCL V4，`bfcl-v4-multi-turn-long-context-v1`，固定 50 道多轮工具调用题 |
| 达标门槛（配套报告口径） | 准确率 ≥ 38%，首 token 延迟中位数 ≤ 20 秒，单请求输出速度 ≥ 10 token/秒，请求可用率 ≥ 99% |

优化配置显式启用 Npugraph_ex、Static Kernel 和 Super Kernel，同时启用提示 token 明细统计，移除基线中显式指定的 `--max-model-len 1048576`，并将每个请求允许的图片数从 1 改为 0。表中增幅对应两套完整配置的对比。[基线配方](https://github.com/modelsphere/model-catalog/blob/4950ea10112f74eacfc563679e407ef24be87739/models/glm-5.3-flash-w8a8/vllm-tp8-ascend-910b4-1-baseline.yaml) · [优化配方](https://github.com/modelsphere/model-catalog/blob/4950ea10112f74eacfc563679e407ef24be87739/models/glm-5.3-flash-w8a8/vllm-tp8-ascend-910b4-1-optimized.yaml)

## 各并发测点

并发数按同时执行的题目计。总吞吐量计入整机处理的输入和输出 token，单请求输出速度只计生成的 token。每小时通过题数剔除评分耗时。

| 题目并发数 | 配置 | 总吞吐量（token/分钟） | 首 token 延迟 P50（ms） | 单请求输出速度（token/秒） | 准确率 | 请求可用率 |
|---:|---|---:|---:|---:|---:|---:|
| 2 | 基线 | 38,580 | 5,125.79 | 10.54 | 48.00% | 99.82% |
| 2 | 优化 | 45,121 | 5,002.85 | 10.75 | 54.00% | 100.00% |
| 4 | 基线 | 68,042 | 6,979.91 | 7.646 | 54.00% | 100.00% |
| 4 | 优化 | 57,893 | 6,337.98 | 8.414 | 54.00% | 99.83% |
| 6 | 基线 | 81,410 | 7,045.74 | 7.071 | 54.00% | 100.00% |
| 6 | 优化 | 81,775 | 7,095.96 | 7.024 | 50.00% | 100.00% |
| 8 | 基线 | 75,893 | 7,606.29 | 6.235 | 52.00% | 99.83% |
| 8 | 优化 | 92,022 | 8,244.36 | 6.181 | 52.00% | 100.00% |

在并发 4、6、8 时，两套配置的单请求输出速度均低于 10 token/秒。每小时通过题数的增幅在微信正文中为 31.6%，在配套报告中为 31.7%。两处展示的通过题数均为 19 → 25 题/小时，按展示值计算为 31.6%。
