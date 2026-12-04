# 带 stride 的按 head 批量矩阵乘（45_strided_batched_matmul_tla）

任务状态为待 A2 真机验证。候选等级为「条件」。目标是 GLM-5.3 ModelSlim 单机八卡 P 的本地子计算（PCP8、PP1、TP1、EP 开启）；单算子基线使用一张空闲 A2。回放 transpose_batchmatmul 前后的真实 stride；对照显式 contiguous 后逐 head 乘法。分别报告省掉 transpose 拷贝的时间和 kernel 时间。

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
bash scripts/build.sh -DCATLASS_ARCH=2201 45_strided_batched_matmul_tla 2>&1 | tee "$WORK/build.log"
cd "$ROOT/output/bin"
./45_strided_batched_matmul_tla 5 256 512 1024 0 2>&1 | tee "$WORK/sample.log"
grep -F 'Compare success' "$WORK/sample.log"
~~~

## 独立验收用例

从 B=5、M=256、N=512、K=1024 开始，再用 B=1 以及两个 head 使用不同权重的合成组，检测 batch 维广播与 stride。

## 开发与对照测试

1. 以固定版本样例的 CMake target 和 Host 入口为起点，在独立工作目录实现需要的 layout、scale、尾块或 epilogue 适配。先保留原版输出，固定随机种子 53，用相同输入回放两版。
2. 仿照注意力吸收权重路径的 npu_transpose_batchmatmul 或其实际后端，记录每个 head 的输入 shape、perm、leading dimension 和 batch stride。本轮使用合成数据即可。可在 vLLM-Ascend 中补齐 layout、dtype 或算子调用封装，并由独立驱动直接调用和验证。
3. 对每个 head 单独取连续逻辑视图，做 FP32 矩阵乘，再按消费端顺序 stack/permute。 先通过样例自带的 golden，再用目标算子固定的 dtype 容差验收。报告 max_abs、超过容差的元素数/总数，整型索引和元数据要求逐项一致。测试前写明容差来源，遇到 NaN/Inf 单独列出。保留一个最小失败输入。

## 性能与交付

先对已有的设备实现逐个测量，记录实现名、shape 和 dtype。在同一 stream 预热 10 次，再独立计时至少 30 次，用 NPU event 或明确同步边界统计 p50/p95（µs）。只有一种实现时交付该实现的基线，对比填“待测”并写明缺少哪一侧。已有同义的 CATLASS 样例可直接作为候选，与 vLLM-Ascend 原生算子比较；先用同一输入验准，再计算加速比。

每个 shape 在计时区外记录算子请求的 workspace 字节数。转换单列为一次性预打包或每次调用，后者计入调用总耗时。缺少可观测接口填“未测”并注明原因。以下命令采一条样例记录，用于核对核名与耗时。

~~~bash
msprof op --application="./45_strided_batched_matmul_tla 5 256 512 1024 0" --output="$WORK/profile"
~~~

交付文件包括修改的补丁、重放命令、环境版本、输入规格、精度表、已测实现的时延和日志路径。分别填写「原版样例」「候选实现的合成用例」「单算子性能」状态，并注明修改位于 CATLASS 或 vLLM-Ascend。模型调用位置只作接口参考，本轮无需服务、真实权重或整网 trace。

[样例、输入约束与编译目标](https://gitcode.com/cann/catlass/tree/66a1c3e3dd02913e29399c0a06cb77c59c164100/examples/45_strided_batched_matmul_tla) · [待核对的模型调用路径](https://github.com/vllm-project/vllm-ascend/blob/2861c3c929f6461636dd36606c4ef5a062e33491/vllm_ascend/attention/sfa_v1.py) · [msprof 说明](https://catlass.readthedocs.io/zh-cn/latest/1_Practice/evaluation/performance_tools/)
