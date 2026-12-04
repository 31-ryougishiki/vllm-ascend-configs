# FP16 输出的 W8A8 专家分组矩阵乘（07_grouped_matmul_slice_m_per_token_dequant_moe）

任务状态为待 A2 真机验证。候选等级为「优先」。目标是 GLM-5.3 ModelSlim 单机八卡 P 的本地子计算（PCP8、PP1、TP1、EP 开启）；单算子基线使用一张空闲 A2。INT8 A[M,K] 与 B[G,K,N]，FP32 token/channel scale，输出 FP16。验证包含空组的累计 groupList，分别比对每个专家的权重、scale 和行区间。实机若要求 BF16，记录转换开销并评估样例 10。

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
bash scripts/build.sh -DCATLASS_ARCH=2201 07_grouped_matmul_slice_m_per_token_dequant_moe 2>&1 | tee "$WORK/build.log"
cd "$ROOT/output/bin"
./07_grouped_matmul_slice_m_per_token_dequant_moe 128 512 1024 2048 0 2>&1 | tee "$WORK/sample.log"
grep -F 'Compare success' "$WORK/sample.log"
~~~

## 独立验收用例

参考小例 G=4、局部组长 [3,0,1,4]、K=256、N=512，groupList 为 [3,3,4,8]；再将组长改为 [8,0,0,0]。在本地驱动固定 groupList 及各组不同的权重，按样例约束放大形状。

## 开发与对照测试

1. 以固定版本样例的 CMake target 和 Host 入口为起点，在独立工作目录实现需要的 layout、scale、尾块或 epilogue 适配。先保留原版输出，固定随机种子 53，用相同输入回放两版。
2. 用合成的 routed experts 输入分别模拟 gate/up 与 down，记录分组编码、路由后 M、每个专家 token 数、W13/W2 的 NZ/转置及输出 dtype。若要适配融合 SwiGLU 的接口，先在融合前边界比对同义中间量。本轮使用合成数据即可。可在 vLLM-Ascend 中补齐 layout、dtype 或算子调用封装，并由独立驱动直接调用和验证。
3. 对第 e 组的独立切片做 INT32 点积，乘对应行 token scale 与该专家逐列 scale，再按 dtype 舍入。另测均匀分组、空组和 token 集中到一个专家；核对行数和组末偏移。 先通过样例自带的 golden，再用目标算子固定的 dtype 容差验收。报告 max_abs、超过容差的元素数/总数，整型索引和元数据要求逐项一致。测试前写明容差来源，遇到 NaN/Inf 单独列出。保留一个最小失败输入。

## 性能与交付

先对已有的设备实现逐个测量，记录实现名、shape 和 dtype。在同一 stream 预热 10 次，再独立计时至少 30 次，用 NPU event 或明确同步边界统计 p50/p95（µs）。只有一种实现时交付该实现的基线，对比填“待测”并写明缺少哪一侧。已有同义的 CATLASS 样例可直接作为候选，与 vLLM-Ascend 原生算子比较；先用同一输入验准，再计算加速比。

每个 shape 在计时区外记录算子请求的 workspace 字节数。转换单列为一次性预打包或每次调用，后者计入调用总耗时。缺少可观测接口填“未测”并注明原因。以下命令采一条样例记录，用于核对核名与耗时。

~~~bash
msprof op --application="./07_grouped_matmul_slice_m_per_token_dequant_moe 128 512 1024 2048 0" --output="$WORK/profile"
~~~

交付文件包括修改的补丁、重放命令、环境版本、输入规格、精度表、已测实现的时延和日志路径。分别填写「原版样例」「候选实现的合成用例」「单算子性能」状态，并注明修改位于 CATLASS 或 vLLM-Ascend。模型调用位置只作接口参考，本轮无需服务、真实权重或整网 trace。

[样例、输入约束与编译目标](https://gitcode.com/cann/catlass/tree/66a1c3e3dd02913e29399c0a06cb77c59c164100/examples/07_grouped_matmul_slice_m_per_token_dequant_moe) · [待核对的模型调用路径](https://github.com/vllm-project/vllm-ascend/blob/2861c3c929f6461636dd36606c4ef5a062e33491/vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py) · [msprof 说明](https://catlass.readthedocs.io/zh-cn/latest/1_Practice/evaluation/performance_tools/)
