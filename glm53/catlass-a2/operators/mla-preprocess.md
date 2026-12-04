# MLA 前处理与投影融合

目标是 GLM-5.3 A2 减层 P 的 MLA 前处理与投影融合。这是需开发或适配的算子任务，基线来自 vLLM-Ascend 的上游测试。可复用 CATLASS 的 [12_quant_matmul](https://gitcode.com/cann/catlass/tree/66a1c3e3dd02913e29399c0a06cb77c59c164100/examples/12_quant_matmul) 作为子计算。当前结果待真机验证。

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
python -m pytest -q -rs "tests/e2e/nightly/single_node/ops/singlecard_ops/test_mla_preprocess.py" 2>&1 | tee "$WORK/baseline.log"
~~~

记录通过、跳过和失败的用例名；全 skip、加载失败或仅 mock 路径应报告为「缺少真机证据」。

## 独立验收用例

以官方单测的最小合法 case 起步；扩展前缀 1/17 个 token 及含 512 个 latent、64 个 rope 分量的 cache 行。

## 实现与用例

1. 用独立驱动显式选定受测分支及权重格式；A2 PCP 可走分解路径，记录 quantized Q/KV 投影、RMSNorm、RoPE、cache 写入各输出。上游 preprocess 用例作为接口参考。
2. 先用 W8A8 投影模板复现单个投影，再逐段融合 norm、RoPE 和写 cache。验证 q_lora_rank=2048、kv_lora_rank=512、rope=64 或实际 config；分别比 Q、KV、index/cache，而非只看最终输出。记录融合入口是否真正命中。
3. 在隔离的开发目录编写可复现驱动，将同一份小输入、本页代表性合成 shape 和边界输入分别送入独立参考、原生实现与候选实现。合成输入记录 shape、dtype、stride、分组与量化格式。可在 vLLM-Ascend 实现薄封装、改原生算子或适配 CATLASS，然后从驱动直接调用；本轮不启动模型或 P/D。
4. 对整数索引、拷贝和排列要求精确相等；浮点结果使用上游对应 dtype/累加深度的容差，预先记录 atol/rtol 及出处。输出逐项最大误差、超限数、最小失败输入，量化舍入和 top-k 并列按上文的算子语义单列。

## 性能验证与回报

基准命令成功后，将驱动缩至一个命中的 kernel 和一个代表 shape。在同一 stream 预热 10 次、计时至少 30 次，使用 NPU event 或首尾显式同步；分别列原生与候选的 p50/p95 微秒、workspace、数据准备及必要通信时间。用 msprof op 记录核名和耗时；以单算子结果验收；不要求线上请求或整网 trace。

交付复现命令、实现 diff、版本、输入规格、数值与性能表、trace 路径。分别填写参考实现、候选实现、单算子性能三项状态，并说明下一处需要修改的代码。

[模型或后端实现](https://github.com/vllm-project/vllm-ascend/blob/2861c3c929f6461636dd36606c4ef5a062e33491/vllm_ascend/attention/sfa_v1.py) · [基线测试源码](https://github.com/vllm-project/vllm-ascend/blob/2861c3c929f6461636dd36606c4ef5a062e33491/tests/e2e/nightly/single_node/ops/singlecard_ops/test_mla_preprocess.py)
