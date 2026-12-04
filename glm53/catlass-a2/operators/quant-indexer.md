# 量化 Lightning Indexer 与 Top-K

目标是 GLM-5.3 A2 减层 P 的 量化 Lightning Indexer 与 Top-K。这是需开发或适配的算子任务，基线来自 vLLM-Ascend 的上游测试。CATLASS 固定版本的 A2 C++ 清单中没有覆盖此完整语义的成品。当前结果待真机验证。

## A2 基线

使用已装好匹配 vLLM、torch_npu、vllm_ascend 原生扩展和测试依赖的 A2 容器。选择空闲卡。若从已构建的同 revision 源码树运行，可直接进入该树；新 checkout 需要能加载与该源码匹配的原生扩展。先确认编译版本和 pytest 项目依赖，保留上游设备标记与 skip 原因。

~~~bash
set -eo pipefail
export ASCEND_RT_VISIBLE_DEVICES="${TEST_NPU:-0}"
WORK=$(mktemp -d)
npu-smi info
python -m pip show vllm vllm-ascend torch torch-npu | grep -E '^(Name|Version):'
REV=2861c3c929f6461636dd36606c4ef5a062e33491
if [ -n "${VLLM_ASCEND_SRC:-}" ]; then
  cd "$VLLM_ASCEND_SRC"  # 已在此 revision 构建的源码树
  test "$(git rev-parse HEAD)" = "$REV"
else
  git clone https://github.com/vllm-project/vllm-ascend.git "$WORK/src"
  cd "$WORK/src"
  git checkout --detach "$REV"
  python -m venv --system-site-packages "$WORK/venv"
  source "$WORK/venv/bin/activate"
  python -m pip install -r requirements-dev.txt
  python -m pip install --no-build-isolation -e .  # 开发容器内编译 A2 原生扩展
fi
python -c 'import torch, torch_npu, vllm_ascend.vllm_ascend_C; assert torch.npu.is_available()'
python -m pytest -q -rs "tests/e2e/nightly/single_node/ops/singlecard_ops/test_quant_lightning_indexer_v2.py" 2>&1 | tee "$WORK/baseline.log"
~~~

记录通过、跳过和失败的用例名；全 skip、加载失败或仅 mock 路径应报告为「缺少真机证据」。

## 独立验收用例

短例 token 数 127，长例 2049 或 4096，构造严格递增分数和并列 cutoff 两种情形；只在原生接口合法范围内传 top-k。

## 实现与用例

1. 按照 full indexer 层的契约生成 Q/K、逐 token scale、权重、page table、有效长度和输出索引；shared 层单独检查索引复用。用短上下文及超过 index_topk=2048 的上下文。
2. 以原生量化 indexer 和独立小规模 FP32 逐头打分为基线，按实际 ReLU、权重汇聚和 causal 边界取 top-k。无并列时比较 ID 集合，有并列按 cutoff 分数检查等价性；检查 padding、非连续物理页和尾 token。
3. 在隔离的开发目录编写可复现驱动，将同一份小输入、本页代表性合成 shape 和边界输入送入独立参考及已有的设备实现；候选接好后复用同一份输入。合成输入记录 shape、dtype、stride、分组与量化格式。可在 vLLM-Ascend 实现薄封装、改原生算子或适配 CATLASS，然后从驱动直接调用；本轮不启动模型或 P/D。
4. 对整数索引、拷贝和排列要求精确相等；浮点结果使用上游对应 dtype/累加深度的容差，预先记录 atol/rtol 及出处。输出逐项最大误差、超限数、最小失败输入，量化舍入和 top-k 并列按上文的算子语义单列。

## 性能验证与回报

先对已有的设备实现逐个测量，记录实现名、shape 和 dtype。在同一 stream 预热 10 次，再独立计时至少 30 次，用 NPU event 或明确同步边界统计 p50/p95（µs）。只有一种实现时交付该实现的基线，对比填“待测”并写明缺少哪一侧。已有同义的 CATLASS 样例可直接作为候选，与 vLLM-Ascend 原生算子比较；先用同一输入验准，再计算加速比。

每个 shape 在计时区外记录算子请求的 workspace 字节数。转换单列为一次性预打包或每次调用，后者计入调用总耗时。缺少可观测接口填“未测”并注明原因。

交付复现命令、实现 diff、版本、输入规格、数值与性能表、trace 路径。分别填写参考实现、候选实现、单算子性能三项状态，并说明下一处需要修改的代码。

[模型或后端实现](https://github.com/vllm-project/vllm-ascend/blob/2861c3c929f6461636dd36606c4ef5a062e33491/vllm_ascend/attention/sfa_v1.py) · [基线测试源码](https://github.com/vllm-project/vllm-ascend/blob/2861c3c929f6461636dd36606c4ef5a062e33491/tests/e2e/nightly/single_node/ops/singlecard_ops/test_quant_lightning_indexer_v2.py)
