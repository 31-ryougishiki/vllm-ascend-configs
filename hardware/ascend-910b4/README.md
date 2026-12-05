# 昇腾 910B4 性能指标

## Atlas 800I A2 单卡与整机规格

华为《Atlas 800I A2 推理服务器 用户指南》按整机型号和模组容量列规格。下表的算力是**峰值稠密算力**，适用于指南所列的 32 GB HCCS、32 GB PCIe 和 64 GB HCCS 三款机型。[华为用户指南，第 3.1 节，表 3-1、3-2（PDF 镜像）](https://serverflow.ru/upload/iblock/367/k7nkridd15nb25y4guaencv93vb506cu/%D0%A0%D1%83%D0%BA%D0%BE%D0%B2%D0%BE%D0%B4%D1%81%D1%82%D0%B2%D0%BE%20%D0%BF%D0%BE%D0%BB%D1%8C%D0%B7%D0%BE%D0%B2%D0%B0%D1%82%D0%B5%D0%BB%D1%8F%20Huawei%20Atlas%20800I%20A2.pdf#page=41)

| 指标 | 单颗 NPU | 单机 8 颗 NPU |
|---|---:|---:|
| FP16 稠密算力 | 280 TFLOPS | 2.24 PFLOPS |
| FP32 稠密算力 | 75 TFLOPS | 0.60 PFLOPS |
| INT8 稠密算力 | 560 TOPS | 4.48 POPS |

| Atlas 800I A2 机型 | 单颗 HBM 容量 | 单颗 HBM 带宽 | 8 卡 HBM 容量合计 | 机内 NPU 互联 |
|---|---:|---:|---:|---|
| 32 GB HCCS 款 | 32 GB | 800 GB/s | 256 GB | 8 卡 HCCS 全互联 |
| 32 GB PCIe 款 | 32 GB | 800 GB/s | 256 GB | PCIe，无 HCCS |
| 64 GB HCCS 款 | 64 GB | 1,600 GB/s | 512 GB | 8 卡 HCCS 全互联 |

HCCS 款每颗 NPU 有 7 条互联链路，合计最大带宽 **392 GB/s**。各款的 NPU 到 CPU 接口均为 PCIe 4.0 ×16，模组最大功耗为 350 W。表中 8 卡 HBM 容量按 8 颗相加。[华为用户指南，表 3-1、3-2](https://serverflow.ru/upload/iblock/367/k7nkridd15nb25y4guaencv93vb506cu/%D0%A0%D1%83%D0%BA%D0%BE%D0%B2%D0%BE%D0%B4%D1%81%D1%82%D0%B2%D0%BE%20%D0%BF%D0%BE%D0%BB%D1%8C%D0%B7%D0%BE%D0%B2%D0%B0%D1%82%D0%B5%D0%BB%D1%8F%20Huawei%20Atlas%20800I%20A2.pdf#page=41) · [华为产品页](https://e.huawei.com/cn/products/computing/ascend/atlas-800i-a2)

**设备名与容量**应分别记录。vLLM Recipes 收录了单卡 32 GB 的 `910B4`、8 卡且每卡 64 GB 的 `910B4`，以及每卡 64 GB 的 `910B4-1` 环境。对照推理报告时，按实机的设备名、每卡容量和整机型号选取上表对应行。[vLLM Recipes 硬件定义](https://github.com/vllm-project/recipes/blob/main/taxonomy.yaml)

## 模型推理实测

### 910B4 × 4 · Qwen3.8-Flash-Next W8A8 · vLLM-Ascend

社区测试使用 TP4、专家并行和 vLLM-Ascend 0.32 RC 源码，关闭推测解码。下表比较原版引擎的同步与异步调度。英文输入 512 token，固定输出 64 token，并发 4。服务已预热，各请求均未命中提示缓存。[测试者的配置、原始数据与复测记录](https://github.com/vllm-project/vllm-ascend/issues/21341)

| 指标 | 同步调度（A1） | 异步调度（B0） |
|---|---:|---:|
| 单请求解码速度中位数（token/s，首轮） | 21.960 | 33.536 |
| 客户端首 token 延迟（秒，首轮） | 0.886448 | 0.923686 |

首轮每种配置测 3 批。首 token 延迟先在每批的 4 个请求内取均值，再对 3 个批次取中位数。异步配置另测 3 批时为 **1.133498 秒**，说明这个负载下解码提速的同时，首 token 延迟也有波动。[测试记录](https://github.com/vllm-project/vllm-ascend/issues/21341)

### 910B4-1 × 8 · GLM-5.3-Flash W8A8 · vLLM-Ascend

ModelSphere 使用 TP8 跑 BFCL V4 多轮长上下文题集。并发 2 时，基线和优化配置均达标，整机输入加输出吞吐从 38,580 提升到 45,121 token/分钟，单请求输出速度从 10.54 提升到 10.75 token/秒。[仓内完整测试条件与 8 组测点](../../glm53/benchmarks/glm-5.3-flash-w8a8/vllm-ascend/910b4-1-tp8/bfcl-v4-multi-turn-long-context.md)
