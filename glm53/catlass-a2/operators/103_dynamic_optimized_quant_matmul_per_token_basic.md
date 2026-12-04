# 按 shape 选择 W8A8 投影模板（103_dynamic_optimized_quant_matmul_per_token_basic）

任务状态为待 A2 真机验证。候选等级为「优先」。目标是 GLM-5.3 ModelSlim 单机八卡 P 的本地子计算（PCP8、PP1、TP1、EP 开启）；单算子基线使用一张空闲 A2。核对 W8A8 per-token/per-channel、ND 和 FP16 输出约束。测试 prefill 通常形状、chunk 尾部与短 token 三个桶，并记录选中 tilingKey。

## 在独立目录复现样例

在已加载匹配 CANN toolkit/ops 的 A2 开发容器执行，选择已分配的空闲物理卡，程序里的 0 指可见设备的逻辑编号。记录 npu-smi、镜像、CANN、驱动和编译器版本。Python 生成数据的样例需按该 revision 的 requirements.txt 准备依赖。

~~~bash
set -eo pipefail
export ASCEND_RT_VISIBLE_DEVICES="${TEST_NPU:-0}"
WORK=$(mktemp -d)
cd "$WORK"
git clone https://gitcode.com/cann/catlass.git
cd catlass
git checkout --detach 66a1c3e3dd02913e29399c0a06cb77c59c164100
ROOT=$PWD
npu-smi info
bash scripts/build.sh -DCATLASS_ARCH=2201 103_dynamic_optimized_quant_matmul_per_token_basic 2>&1 | tee "$WORK/build.log"
export LD_LIBRARY_PATH="$ROOT/output/shared_lib:$ROOT/output/shared_lib/lib:${LD_LIBRARY_PATH:-}"
cd "$ROOT/output/bin"
./103_dynamic_optimized_quant_matmul_per_token_basic 256 512 1024 0 1 0 2>&1 | tee "$WORK/sample.log"
grep -F 'Compare success' "$WORK/sample.log"
~~~

## 独立验收用例

以 (M,N,K)=(256,512,1024) 为基线。增加小 M（16）、非整 tile 的 M（257）；模板支持时加 (128,2048,6144)。给不同的行/列设置不同正 scale，另设全零激活行、INT8 正负极值。

## 开发与对照测试

1. 以固定版本样例的 CMake target 和 Host 入口为起点，在独立工作目录实现需要的 layout、scale、尾块或 epilogue 适配。先保留原版输出，固定随机种子 53，用相同输入回放两版。
2. 在 npu_quant_matmul 前记录本地 M/N/K、scale 形状和格式、权重转置/NZ 以及输出 dtype。用合成输入分别模拟 dense FFN 或注意力投影的 prefill 主 chunk 和尾 chunk。本轮使用合成数据即可。可在 vLLM-Ascend 中补齐 layout、dtype 或算子调用封装，并由独立驱动直接调用和验证。
3. 在 CPU 将 INT8 转成 INT32 做点积，再用 FP32 乘每行激活 scale 和每列权重 scale、转换目标 dtype；记录权重零点和 bias，存在时按原调用公式计入。 先通过样例自带的 golden，再用目标算子固定的 dtype 容差验收。报告 max_abs、超过容差的元素数/总数，整型索引和元数据要求逐项一致。测试前写明容差来源，遇到 NaN/Inf 单独列出。保留一个最小失败输入。

## 性能与交付

先对已有的设备实现逐个测量，记录实现名、shape 和 dtype。在同一 stream 预热 10 次，再独立计时至少 30 次，用 NPU event 或明确同步边界统计 p50/p95（µs）。只有一种实现时交付该实现的基线，对比填“待测”并写明缺少哪一侧。已有同义的 CATLASS 样例可直接作为候选，与 vLLM-Ascend 原生算子比较；先用同一输入验准，再计算加速比。

每个 shape 在计时区外记录算子请求的 workspace 字节数。转换单列为一次性预打包或每次调用，后者计入调用总耗时。缺少可观测接口填“未测”并注明原因。以下命令采一条样例记录，用于核对核名与耗时。

~~~bash
msprof op --application="./103_dynamic_optimized_quant_matmul_per_token_basic 256 512 1024 0 1 0" --output="$WORK/profile"
~~~

交付文件包括修改的补丁、重放命令、环境版本、输入规格、精度表、已测实现的时延和日志路径。分别填写「原版样例」「候选实现的合成用例」「单算子性能」状态，并注明修改位于 CATLASS 或 vLLM-Ascend。模型调用位置只作接口参考，本轮无需服务、真实权重或整网 trace。

[样例、输入约束与编译目标](https://gitcode.com/cann/catlass/tree/66a1c3e3dd02913e29399c0a06cb77c59c164100/examples/103_dynamic_optimized_quant_matmul_per_token_basic) · [待核对的模型调用路径](https://github.com/vllm-project/vllm-ascend/blob/2861c3c929f6461636dd36606c4ef5a062e33491/vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py) · [msprof 说明](https://catlass.readthedocs.io/zh-cn/latest/1_Practice/evaluation/performance_tools/)
