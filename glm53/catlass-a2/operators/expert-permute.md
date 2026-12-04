# MoE token 分发、重排与合并

目标是 GLM-5.3 A2 减层 P 的 MoE token 分发、重排与合并。这是需开发或适配的算子任务，基线来自 PyTorch/torch_npu 的小型可复现实验。CATLASS 固定版本的 A2 C++ 清单中没有覆盖此完整语义的成品。当前结果待真机验证。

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
ids = torch.tensor([[0,2],[2,0],[0,2],[2,0]])
w = torch.tensor([[.25,.75],[.5,.5],[.75,.25],[.5,.5]])
x = torch.arange(16).reshape(4,4).float()
ref = sum(w[:,j,None] * x * (1 + ids[:,j,None]) for j in range(2))
routes = ids.flatten().npu()
order = routes.argsort()
tokens = torch.arange(4).repeat_interleave(2).npu()[order]
y = x.npu()[tokens] * (1 + routes[order,None])
restored = y[order.argsort()].reshape(4,2,4)
torch.testing.assert_close((restored * w.npu()[:,:,None]).sum(1).cpu(), ref)
print("PASS local reorder reference")
PY
~~~

这一步只验证参考计算及输入生成可重放。开发阶段另行调用目标后端；以单算子 trace 确认命中的 kernel。

## 独立验收用例

T=4、E=3、top-2 含空专家；随后 T=17、E=32、top-8。给 token 和专家双重编号以便识别错序或多算。

## 实现与用例

1. 从 local rank 的 token、top-k expert IDs、路由权重与反向索引出发。固定 4 个 token、2 路由、3 个专家，再用合成 top-8 和逻辑专家映射。
2. 先用逐 token scatter→按专家编号分桶→按原索引加权求和作为 oracle；令每个专家输出不同的已知线性函数以识别错桶和错权重。覆盖空专家及同 token 的多专家贡献。本轮验证本地重排；跨机交换留待后续。
3. 在隔离的开发目录编写可复现驱动，将同一份小输入、本页代表性合成 shape 和边界输入送入独立参考及已有的设备实现；候选接好后复用同一份输入。合成输入记录 shape、dtype、stride、分组与量化格式。可在 vLLM-Ascend 实现薄封装、改原生算子或适配 CATLASS，然后从驱动直接调用；本轮不启动模型或 P/D。
4. 对整数索引、拷贝和排列要求精确相等；浮点结果使用上游对应 dtype/累加深度的容差，预先记录 atol/rtol 及出处。输出逐项最大误差、超限数、最小失败输入，量化舍入和 top-k 并列按上文的算子语义单列。

## 性能验证与回报

先对已有的设备实现逐个测量，记录实现名、shape 和 dtype。在同一 stream 预热 10 次，再独立计时至少 30 次，用 NPU event 或明确同步边界统计 p50/p95（µs）。只有一种实现时交付该实现的基线，对比填“待测”并写明缺少哪一侧。已有同义的 CATLASS 样例可直接作为候选，与 vLLM-Ascend 原生算子比较；先用同一输入验准，再计算加速比。

每个 shape 在计时区外记录算子请求的 workspace 字节数。转换单列为一次性预打包或每次调用，后者计入调用总耗时。缺少可观测接口填“未测”并注明原因。

交付复现命令、实现 diff、版本、输入规格、数值与性能表、trace 路径。分别填写参考实现、候选实现、单算子性能三项状态，并说明下一处需要修改的代码。

[模型或后端实现](https://github.com/vllm-project/vllm-ascend/blob/2861c3c929f6461636dd36606c4ef5a062e33491/vllm_ascend/ops/fused_moe/token_dispatcher.py)
