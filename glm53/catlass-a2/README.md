# GLM-5.3 单机 A2 算子开发与验证任务

每个链接是一份可独立派给远程 agent 的任务。优先从 W8A8 分组矩阵乘、普通量化投影和实际命中的 indexer / SFA 开始。当前均为计划，尚无本仓 A2 实测结果。

## 范围与分派顺序

输入为 GLM-5.3 ModelSlim，主场景是前八层、PCP8/PP1/TP1、EP 开启的 [单机 Prefill](../pd/a2/reduced-p/README.md)。普通 W8A8 与 W8A8C8 按实际权重分别建基线。以下盘点固定在 CATLASS `66a1c3e3d` 的 `EXAMPLE_ATLASA2` 全部 **49** 个 C++ target，并对 vLLM-Ascend 推理中有意义、缺少完整 CATLASS 成品的计算另列开发任务。未加入 A2 CMake 清单的目录（如 35、36）及仅声明支持 950 的 DSL 样例不计为 A2 可执行基线。[编译注册表](https://gitcode.com/cann/catlass/blob/66a1c3e3dd02913e29399c0a06cb77c59c164100/examples/CMakeLists.txt) · [vLLM-Ascend 来源](https://github.com/vllm-project/vllm-ascend/tree/2861c3c929f6461636dd36606c4ef5a062e33491)

| 模型阶段 | 优先分派 | 首先要采集的内容 |
| --- | --- | --- |
| Embedding、层前归一化 | embedding、rmsnorm-residual | token 顺序、残差输出与别名 |
| Attention 前处理、Q/K/V 与 O 投影 | 12、42、103、mla-preprocess、rope、01/45 | 本地矩阵维度、转置与 NZ，前处理是否融合 |
| Full/shared indexer 与 SFA | quant-indexer、indexer-cache、sparse-attn 或 c8-sparse-attn | 有效 top-k、page table、Q/K 分量、KV dtype、复用层 |
| PCP 布局与 KV 写入 | pcp-kv-copy、pcp-gather | 每 rank 局部 token 序、slot、padding、scale 与通信占比 |
| Dense/shared FFN | dynamic-quant、12、42、28、dequant-swiglu | gate/up 拼接次序、激活与重新量化边界 |
| Routed MoE | expert-router、expert-permute、07、10、gmm-swiglu-quant | 每专家行数、W13/W2 权重布局、scale 和反向映射 |
| 末层归一化、LM head、短 token 投影 | rmsnorm-residual、00、17/18 | 哪些 token 计算 logits、实际浮点精度及权重布局 |

完整模型的公共 config 给出 hidden size 6144、前三层 dense、256 个 routed experts、每 token 选 8 个、Q/KV LoRA rank 2048/512、index top-k 2048。它们是逻辑尺寸；例如 PCP8 不意味着把 hidden size 除以 8，专家分桶后的 M 也不能用请求总长简单除以 8 代替。[公共模型配置](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-w8a8c8/resolve/master/config.json)

## 本轮交付边界

每个 agent 只运行本页链接的单算子基线、适配实现和合成输入回放，无需权重或服务。允许在 vLLM-Ascend 的 Python 封装、C++/Ascend C 扩展或 CATLASS 内做改动，由测试驱动直接调用。先单卡，PCP 相关的 slot/字节排列可在一张卡循环构造八个逻辑 rank；只有需要验证真实 collective 时使用任务所列双卡用例，通信数据单列。服务配置用于提供接口和拓扑背景，不作为算子通过条件。

各文档的「独立验收用例」给出初始输入。注明真实算子 shape 与合成 shape 的区别；同义计算、同 dtype、相同布局开销下才能比较时延。每张卡同一时间只做一项性能实验。

**两套源码版本要分别记录。** 独立 CATLASS C++ 样例使用 66a1c3e3。vLLM-Ascend 此次快照在 .gitmodules 中声明的 CATLASS 依赖是 41bf90da655bba3c66d0acd7e00abe33960ecfd6。移植需要新 API 时，在隔离构建中核对实际 include 来源、做最小适配，并单独运行目标算子。记录插件构建使用的 vLLM、CANN、torch_npu 与自定义算子版本。[插件依赖声明](https://github.com/vllm-project/vllm-ascend/blob/2861c3c929f6461636dd36606c4ef5a062e33491/.gitmodules)

## CATLASS C++ 候选（34 份）

「优先」表示样例数学与 W8A8 子计算匹配，「条件」需先核对 shape、格式或融合边界，「参考」用于基线或组件迁移。即使官方用例通过，也仍须按各文档回放针对该算子的合成 shape。分组样例 07 输出 FP16、10 输出 BF16，不能仅按核耗时横比。19 是 decode MLA 参考；23/40 是分页 attention 参考，这三项均未覆盖整个 GLM 稀疏 attention 契约。

| 顺序 | 单算子开发测试文档 | CATLASS target |
| --- | --- | --- |
| 优先 | [FP16 输出的 W8A8 专家分组矩阵乘](operators/07_grouped_matmul_slice_m_per_token_dequant_moe.md) | `07_grouped_matmul_slice_m_per_token_dequant_moe` |
| 优先 | [BF16 输出的 W8A8 专家分组矩阵乘](operators/10_grouped_matmul_slice_m_per_token_dequant.md) | `10_grouped_matmul_slice_m_per_token_dequant` |
| 优先 | [W8A8 逐 token 与逐通道反量化矩阵乘](operators/12_quant_matmul.md) | `12_quant_matmul` |
| 优先 | [TLA 优化 W8A8 投影](operators/42_quant_optimized_matmul_tla.md) | `42_quant_optimized_matmul_tla` |
| 优先 | [多核 Split-K 的 W8A8 投影](operators/52_quant_multi_core_splitk_matmul_tla.md) | `52_quant_multi_core_splitk_matmul_tla` |
| 优先 | [按 shape 选择 W8A8 投影模板](operators/103_dynamic_optimized_quant_matmul_per_token_basic.md) | `103_dynamic_optimized_quant_matmul_per_token_basic` |
| 条件 | [按 head 的批量矩阵乘](operators/01_batched_matmul.md) | `01_batched_matmul` |
| 条件 | [投影与残差加法融合](operators/03_matmul_add.md) | `03_matmul_add` |
| 条件 | [非对齐尺寸的矩阵乘](operators/04_padding_matmul.md) | `04_padding_matmul` |
| 条件 | [通用分组矩阵乘](operators/08_grouped_matmul.md) | `08_grouped_matmul` |
| 条件 | [Split-K 矩阵乘](operators/09_splitk_matmul.md) | `09_splitk_matmul` |
| 条件 | [含缩放和累加的 GEMM](operators/15_gemm.md) | `15_gemm` |
| 条件 | [各组独立形状及系数的 GEMM](operators/16_group_gemm.md) | `16_group_gemm` |
| 条件 | [Vector 核 GEMV](operators/17_gemv_aiv.md) | `17_gemv_aiv` |
| 条件 | [Cube 核 GEMV](operators/18_gemv_aic.md) | `18_gemv_aic` |
| 条件 | [矩阵乘加通道 bias](operators/20_matmul_bias.md) | `20_matmul_bias` |
| 条件 | [预取及 zN 权重布局](operators/21_basic_matmul_preload_zN.md) | `21_basic_matmul_preload_zN` |
| 条件 | [Padding 与 Split-K 组合](operators/22_padding_splitk_matmul.md) | `22_padding_splitk_matmul` |
| 条件 | [L1 常驻 A 的矩阵乘](operators/25_matmul_full_loadA.md) | `25_matmul_full_loadA` |
| 条件 | [矩阵乘融合 SiLU](operators/28_matmul_silu.md) | `28_matmul_silu` |
| 条件 | [小形状单波矩阵乘](operators/31_small_matmul.md) | `31_small_matmul` |
| 条件 | [单核内沿 K 分轮累加](operators/34_single_core_splitk_matmul.md) | `34_single_core_splitk_matmul` |
| 条件 | [Stream-K 矩阵乘](operators/37_streamk_matmul.md) | `37_streamk_matmul` |
| 条件 | [A 常驻 L1 的 W8A8 投影](operators/44_quant_matmul_full_loadA_tla.md) | `44_quant_matmul_full_loadA_tla` |
| 条件 | [带 stride 的按 head 批量矩阵乘](operators/45_strided_batched_matmul_tla.md) | `45_strided_batched_matmul_tla` |
| 参考 | [基础矩阵乘](operators/00_basic_matmul.md) | `00_basic_matmul` |
| 参考 | [按 token 分组的浮点专家矩阵乘](operators/02_grouped_matmul_slice_m.md) | `02_grouped_matmul_slice_m` |
| 参考 | [预取及 ShuffleK 矩阵乘](operators/06_optimized_matmul.md) | `06_optimized_matmul` |
| 参考 | [TLA 布局的基础矩阵乘](operators/13_basic_matmul_tla.md) | `13_basic_matmul_tla` |
| 参考 | [TLA 优化矩阵乘](operators/14_optimized_matmul_tla.md) | `14_optimized_matmul_tla` |
| 参考 | [分页 MLA decode](operators/19_mla.md) | `19_mla` |
| 参考 | [分页因果 Flash Attention](operators/23_flash_attention_infer.md) | `23_flash_attention_infer` |
| 参考 | [TLA 分页因果 Flash Attention](operators/40_flash_attention_infer_tla.md) | `40_flash_attention_infer_tla` |
| 参考 | [按 shape 选择浮点矩阵乘模板](operators/102_dynamic_optimized_matmul.md) | `102_dynamic_optimized_matmul` |

## 需开发或适配的算子（15 份）

- [逐 token 动态量化](operators/dynamic-quant.md)
- [RMSNorm 与残差相加](operators/rmsnorm-residual.md)
- [部分维度的旋转位置编码](operators/rope.md)
- [MLA 前处理与投影融合](operators/mla-preprocess.md)
- [量化 Lightning Indexer 与 Top-K](operators/quant-indexer.md)
- [量化 indexer 缓存维护与复用](operators/indexer-cache.md)
- [稀疏注意力普通 KV](operators/sparse-attn.md)
- [INT8 KV 稀疏注意力](operators/c8-sparse-attn.md)
- [PCP 本地 KV 写回与槽位重排](operators/pcp-kv-copy.md)
- [PCP 量化张量聚合与顺序还原](operators/pcp-gather.md)
- [专家 W13 分组投影、SwiGLU 与量化融合](operators/gmm-swiglu-quant.md)
- [反量化、SwiGLU 与重新量化](operators/dequant-swiglu.md)
- [专家门控打分与路由 Top-K](operators/expert-router.md)
- [MoE token 分发、重排与合并](operators/expert-permute.md)
- [词嵌入查表](operators/embedding.md)

## 其余 A2 注册样例的筛选依据

| target | 当前场景判断 |
| --- | --- |
| `05_grouped_matmul_slice_k` | 按 K 分组，对应归约轴切片；本模型专家前向沿 token/M 分组。 |
| `11_grouped_matmul_slice_k_per_token_dequant` | 按 K 分组再反量化，缺少已知同义专家前向调用。 |
| `24_conv_bias` | 卷积加 bias；文本 GLM-5.3 该路径无卷积。 |
| `26_matmul_relu` | ReLU 与目标 FFN 的 SwiGLU 语义不同。 |
| `27_matmul_gelu` | GELU 与目标 FFN 的 SwiGLU 语义不同。 |
| `29_a2_fp8_e4m3_matmul` | E4M3 权重/激活与 W8A8 INT8 契约不同。 |
| `30_w8a16_matmul` | W8A16 与目标 W8A8 激活量化不同。 |
| `32_w4a8_matmul` | W4A8 需要不同权重。 |
| `33_basic_conv2d` | 二维卷积；文本推理无对应算子。 |
| `38_w4a4_matmul_per_token_per_channel_dequant` | INT4 激活/权重，与当前 checkpoint 不符。 |
| `41_sparse_matmul_tla` | 需要 2:4 结构化稀疏权重；DSA 的 token 稀疏性不满足这个约束。 |
| `75_symm` | 要求对称系数矩阵，普通投影无该约束。 |
| `76_trmm` | 要求三角矩阵，causal mask 并不使投影成为 TRMM。 |
| `77_planar_complex_matmul` | 复数平面 GEMM；当前 RoPE 为实数成对旋转。 |
| `78_x_attention` | 多 beam 共享前缀的单步 decode；本 P 路径和普通 D 的采样设置没有此条件。 |

Mooncake 的 P/D 交接、HCCL 集体通信、HTTP 代理和关闭的 MTP 不作为单卡 CATLASS 内核立项。通信相关任务只评价可独立重放的重排或 pack/unpack，整机通信单列。实际拓扑、量化格式或算子 trace 发生变化时，按新契约重新筛选。

## 验收结果

先列出实际调用的设备实现及版本。只有一个实现时，提交它的正确性和 p50/p95（µs），对比项填“待测”，注明缺少原生调用或候选适配。对于已分派的开发任务，单侧基线是阶段结果，候选开发和对比仍待完成。已有 CATLASS 样例若与目标原生算子功能、输入语义和输出精度一致，可以直接充当候选；CPU golden 只负责验准。

| 项目 | 记录方式 |
| --- | --- |
| 单侧时延 | 每个 shape 同一 stream 预热 10 次，至少 30 个设备侧计时样本，报告样本数和 p50/p95。单次 profiler 记录只用于归因。 |
| 双侧对比 | 同一设备、同一输入、同一输出 dtype，分别报告 kernel 时延和含必要适配的调用时延。两侧通过精度验证后，按相同边界计算加速比。 |
| Workspace | 在 Host 已有 workspace 查询或临时缓冲申请处记录字节数及来源，每个 shape 在计时区外打印一次。接口返回 0 时报告“请求 0 B”；未暴露或未测量时写原因。该数值不代表整卡峰值显存。 |
| 格式转换 | 按实际路径记录源/目标 layout 和耗时。权重一次性预打包单列，每次调用的转换同时计入调用总耗时。路径无需转换时注明输入布局；转换融合在 kernel 内时注明已包含、不可单独计时。 |

例如样例 07 的 Host 已经执行 `size_t sizeWorkspace = matmulOp.GetWorkspaceSize(arguments);`。可在该行后添加以下日志，复用已有返回值。重新构建并运行原 shape，连同 shape、提交号和插桩 diff 保存输出。[固定版本样例源码](https://gitcode.com/cann/catlass/blob/66a1c3e3dd02913e29399c0a06cb77c59c164100/examples/07_grouped_matmul_slice_m_per_token_dequant_moe/grouped_matmul_slice_m_per_token_dequant_moe.cpp)

~~~cpp
std::cout << "workspace_bytes=" << sizeWorkspace << '\n';
~~~

每份回报附环境和提交、实际卡数、复现命令、通过/跳过的用例、输入规格、误差、日志及补丁路径。分别填写样例验证、适配开发和性能对比的状态。
