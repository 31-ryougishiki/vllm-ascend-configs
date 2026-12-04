# 逐 token 动态量化

目标是 GLM-5.3 A2 减层 P 的 逐 token 动态量化。这是需开发或适配的算子任务，基线来自 PyTorch/torch_npu 的小型可复现实验。可复用 CATLASS 的 [12_quant_matmul](https://gitcode.com/cann/catlass/tree/66a1c3e3dd02913e29399c0a06cb77c59c164100/examples/12_quant_matmul) 作为子计算。当前结果待真机验证。

## A2 基线

使用已装好匹配 vLLM、torch_npu、vllm_ascend 原生扩展和测试依赖的 A2 容器。选择空闲卡。若从已构建的同 revision 源码树运行，可直接进入该树；新 checkout 需要能加载与该源码匹配的原生扩展。先确认编译版本和 pytest 项目依赖，保留上游设备标记与 skip 原因。

~~~bash
set -eo pipefail
export ASCEND_RT_VISIBLE_DEVICES="${TEST_NPU:-0}"
WORK=$(mktemp -d)
npu-smi info
python -m pip show vllm vllm-ascend torch torch-npu | grep -E '^(Name|Version):'
python - <<'PY' 2>&1 | tee "$WORK/baseline.log"
import torch, torch_npu
torch.manual_seed(53)
x = torch.randn(17, 6144, dtype=torch.bfloat16)
x[0].zero_()
x[1, 0] = 64
q, s = torch_npu.npu_dynamic_quant(x.npu(), dst_type=torch.int8)
q, s = q.cpu(), s.cpu().float().reshape(-1, 1)
assert torch.isfinite(s).all() and q.dtype == torch.int8
error = (q.float() * s - x.float()).abs().amax(dim=1)
assert (error <= s.flatten().abs() * 0.55 + 1e-5).all(), (error, s)
print("PASS", error.max().item())
PY
~~~

这一步只验证参考计算及输入生成可重放。开发阶段另行调用目标后端；以单算子 trace 确认命中的 kernel。

## 独立验收用例

M=1、17、256，H=6144，固定种子和全零行。

## 实现与用例

1. x[M,6144] 为 BF16；以固定种子构造 M=1、17、256 的全零行、常量行、大离群值。可从 Python 直接调用 torch_npu.npu_dynamic_quant。
2. 从样例 12 的上游边界实现激活量化/scale 输出或融合到前序算子。FP32 参考逐行计算 absmax、scale 和舍入/截断，按原生定义处理零行。检查 scale 方向、离群行和反量化误差；禁止用预先量化的输入绕过本算子。
3. 在隔离的开发目录编写可复现驱动，将同一份小输入、本页代表性合成 shape 和边界输入分别送入独立参考、原生实现与候选实现。合成输入记录 shape、dtype、stride、分组与量化格式。可在 vLLM-Ascend 实现薄封装、改原生算子或适配 CATLASS，然后从驱动直接调用；本轮不启动模型或 P/D。
4. 对整数索引、拷贝和排列要求精确相等；浮点结果使用上游对应 dtype/累加深度的容差，预先记录 atol/rtol 及出处。输出逐项最大误差、超限数、最小失败输入，量化舍入和 top-k 并列按上文的算子语义单列。

## 性能验证与回报

基准命令成功后，将驱动缩至一个命中的 kernel 和一个代表 shape。在同一 stream 预热 10 次、计时至少 30 次，使用 NPU event 或首尾显式同步；分别列原生与候选的 p50/p95 微秒、workspace、数据准备及必要通信时间。用 msprof op 记录核名和耗时；以单算子结果验收；不要求线上请求或整网 trace。

交付复现命令、实现 diff、版本、输入规格、数值与性能表、trace 路径。分别填写参考实现、候选实现、单算子性能三项状态，并说明下一处需要修改的代码。

[模型或后端实现](https://github.com/vllm-project/vllm-ascend/blob/2861c3c929f6461636dd36606c4ef5a062e33491/vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py)
