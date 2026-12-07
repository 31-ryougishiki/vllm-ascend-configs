# A2 单算子测试：KvQuantSparseFlashAttention，1024 × 64 × 576

用一张 Atlas A2 比较 CANN 内置 `KvQuantSparseFlashAttention` 和个人分支的 `KvQuantSparseFlashAttentionVllm`。已在 CPU 检查合成输入、分页参考计算和尾部索引。A2 编译、数值与时延等待实测。[候选提交](https://github.com/31-ryougishiki/vllm-ascend/commit/91750fa70b08ffd849be0a6d9dbf755edc03fbcf) · [单算子脚本](https://github.com/31-ryougishiki/vllm-ascend/blob/91750fa70b08ffd849be0a6d9dbf755edc03fbcf/benchmarks/benchmark_a2_kv_quant_sparse_flash_attention.py)

## 现场输入与复现假设

原始 Input Shapes 如下，两个空位置对应可选的 K/V 反量化 scale 输入。

```text
1024,64,576;62734,128,1,656;62734,128,1,656;1024,1,2048;;;2,1563;2;2
```

| 现场核名 | 耗时 ms | 占比 | mac_ratio | mte2 | fixpipe |
| --- | ---: | ---: | ---: | ---: | ---: |
| KvQuantSparseFlashAttention | 4.0479 | 40.55% | 0.302 | 0.425 | 0.456 |

脚本采用以下可复现的输入值。若要与现场逐项对齐，请同时核对原 trace 的 dtype、scale_value、稀疏模式、两个请求的实际长度、页表和 top-k 分布。它们会影响访问局部性和耗时。

| 输入 | `--case profile` |
| --- | --- |
| Q | TND，默认 BF16，支持 `--dtype float16`。1024 个 query token、64 个头，每头 NoPE 512 + RoPE 64 |
| K、V | 同一份 INT8 PA_BSND 缓存，共 62734 个物理页，每页 128 个 token、1 个 KV 头。每行依次为 512 字节 INT8、128 字节同 Q dtype 的 RoPE、4 个 FP32 scale，共 656 字节。仅这份缓存占 5,267,648,512 字节，另需 Q、输出及算子 workspace |
| 页表与序列 | INT32 页表 [2, 1563]。两个请求各取随机分散且互不重叠的物理页。Q 的累计结束位置为 [512, 1024]，各请求实际 KV 长度为 [200000, 199971] |
| 稀疏索引 | INT32 [1024, 1, 2048]。逐 query 从因果可见前缀中无放回抽样。固定 seed 1024 |
| 属性 | `sparse_mode=3`、`sparse_block_size=1`、`attention_mode=2`、K/V 量化模式 2、`quant_scale_repo_mode=1`、`tile_size=128`，无 LSE。默认 scale 为 1/√576，可用 `--scale` 传入模型实际值 |

## 优化位置

CATLASS 的 A2 MLA 样例将 QK、在线 softmax、PV、输出重缩放分块流水，使用 ping-pong 缓冲交叠相邻块的 Cube 与 Vector 工作。其通用内核还复用驻留 L1 的 K 数据。这里借鉴的是跨块复用的思路，具体复用对象是稀疏索引翻译所需的页表。实现沿用 vLLM-Ascend 的 C8 解包、反量化和 attention 流水。[CATLASS 19_mla 设计与源码](https://gitcode.com/cann/catlass/tree/082568d0f3df255ab1d7ae0708deea5f8945e374/examples/19_mla)

上游 main 在常规 C8、RoPE64、无需 LSE 的模型路径调用 torch_npu 内置算子。上游自定义 arch22 内核另有向量化地址计算，但 RoPE64 搭配 1563 列的页表会走标量查表。候选将每个 AIV 的 12 KiB 相关 UB 从「4 KiB 页表 + 8 KiB 有效长度与地址」调整为「8 KiB 页表 + 4 KiB 有效长度与地址」。1563 个 INT32 页号占 6252 字节，可整行搬入并在同一批次的后续 tile 命中。2048 个候选按 S2 tile 翻译物理行地址。短尾和不适用的分核仍可走原标量逻辑。[上游模型入口](https://github.com/vllm-project/vllm-ascend/blob/08098d0e7776961b1c9a831d2505e3201440c44c/vllm_ascend/device/device_op.py) · [内核差异](https://github.com/31-ryougishiki/vllm-ascend/compare/08098d0e7776961b1c9a831d2505e3201440c44c...91750fa70b08ffd849be0a6d9dbf755edc03fbcf)

个人分支在 A2 常规模型路径上，对 Q [1024, 64, 576]、INT8 packed KV、页长 128、top-k 2048、页表宽度 1025–2048 和上述模式选择自定义算子。KV、索引及页表须连续且自定义扩展可用。下方脚本直接调用两个算子，分别测量设备端执行。模型端另有分发测试。

## 构建并运行

使用具备编译器、CANN toolkit/ops、兼容的 vLLM、torch 和 torch_npu 的 A2 开发容器。选择一张空闲卡并保留构建日志。从新的目录构建固定提交，避免沿用其它 checkout 的算子包。

```bash
set -euo pipefail
export ASCEND_RT_VISIBLE_DEVICES="${TEST_NPU:-0}"
WORK=$(mktemp -d)
printf '本轮测试目录 %s\n' "$WORK"
git clone --branch perf/a2-qsfa-gather https://github.com/31-ryougishiki/vllm-ascend.git "$WORK/src"
cd "$WORK/src"
git checkout --detach 91750fa70b08ffd849be0a6d9dbf755edc03fbcf
git submodule update --init --recursive
python -m venv --system-site-packages "$WORK/venv"
source "$WORK/venv/bin/activate"
npu-smi info | tee "$WORK/npu.txt"
COMPILE_CUSTOM_KERNELS=1 python -m pip install --no-deps --no-build-isolation -v -e . 2>&1 | tee "$WORK/build.log"
python -m pip show torch torch-npu vllm vllm-ascend | grep -E '^(Name|Version|Editable project location):'
python -c 'import torch, torch_npu; from vllm_ascend.utils import enable_custom_op; assert torch.npu.is_available() and enable_custom_op(); print(torch.npu.get_device_name(0), torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention_vllm)'
```

```bash
BENCH=benchmarks/benchmark_a2_kv_quant_sparse_flash_attention.py
# 3126 个物理页，保留 [2, 1563] 页表。先验常规输入，再验四个有效 top-k 长度 127/257/511/1025。
python "$BENCH" --case compact --warmup 1 --iters 2 2>&1 | tee "$WORK/compact.log"
python "$BENCH" --case tail --warmup 1 --iters 2 2>&1 | tee "$WORK/tail.log"
# 正式比较使用现场所有张量形状。若已知 Q dtype 或 scale，请在三条命令中一致设置。
python "$BENCH" --case profile --impl both --warmup 10 --iters 30 2>&1 | tee "$WORK/profile.log"
```

脚本先在相同输入上逐元素比较两种设备输出，并对第 0、511、512、1023 行的所有头做独立参考校验。参考实现按逻辑 token 查页表、解包四组 scale、将反量化值舍入到 Q dtype，再用 CPU FP32 计算 softmax(QKᵀ × scale)V。输出须形状与 dtype 正确、全量 A/B 无非有限值、超限数为零。BF16 沿用上游随机测试的 atol=0.06、rtol=0.0078125；FP16 合成随机输入采用 atol=0.01、rtol=0.005。任一校验失败会打印标签、最大绝对误差、超限元素数并以非零状态退出。[上游 C8 数值用例](https://github.com/vllm-project/vllm-ascend/blob/08098d0e7776961b1c9a831d2505e3201440c44c/tests/e2e/nightly/single_node/ops/singlecard_ops/test_kv_quant_sparse_flash_attention_vllm.py)

计时排除造数、页初始化、CPU 回读和精度检查。预热后交替交换两版的先后顺序，以同一 stream 的 NPU event 输出每次耗时、p50、p95（ms）及 `speedup_p50 = CANN p50 / 候选 p50`。现场 4.0479 ms 的采集口径和输入内容都需单独核对。若要再区分「切换至自定义算子」与「本次内核修改」的收益，在另一套相同 A2 环境编译上游基点 `08098d0e7`，复制本脚本并运行 `--impl candidate --case profile`，该环境中此入口即原版自定义核。

已安装项目测试依赖的容器还可执行以下检查。第二条覆盖原算子布局和精度回归。

```bash
python -m pytest -q tests/ut/attention/test_sfa_v1.py -k rope64_wide_page_table_dispatch
python -m pytest -q -rs tests/e2e/nightly/single_node/ops/singlecard_ops/test_kv_quant_sparse_flash_attention_vllm.py
```

## 采集核名与流水指标

```bash
for impl in cann candidate; do
  msprof --application="python $BENCH --case profile --impl $impl --warmup 3 --iters 5" \
    --output="$WORK/msprof-$impl" --ai-core=on --aic-metrics=PipeUtilization --task-time=l1
done
find "$WORK" -name 'op_summary*.csv'
```

在各自的 `op_summary*.csv` 按算子类型筛出 `KvQuantSparseFlashAttention` 与 `KvQuantSparseFlashAttentionVllm`，核对最后 5 次调用的形状、任务耗时和指标。将 Task Duration 的 µs 除以 1000 得到 ms。保留设备实际列名，尤其区分 AIC 与 AIV 的 MTE2，并同时记录绝对耗时。三个流水占比本身不能确定阻塞原因。[msProf 输出字段](https://gitcode.com/Ascend/msprof/blob/26.1.0/docs/en/user_guide/profile_data_file_references.md)

| 来源 | 精度（超限数） | event p50 / p95 ms | kernel ms | mac_ratio | mte2 | fixpipe |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 现场 profile | 未提供 | 未提供 | 4.0479 | 0.302 | 0.425 | 0.456 |
| 同卡 CANN | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| 同卡候选 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |

## 如何回传数据以继续优化

**首轮跑通后，把下面生成的压缩包直接附在当前聊天，写一句「这是 A2 单算子第 1 轮，请继续优化」即可。** 如果暂时只能贴文字，贴 `profile.log` 中以 `{` 开头的全部 JSON 行，再附代码提交号和环境版本。它们包含运行参数、三组精度检查、两版的逐次耗时及 p50/p95，足以先判断精度和收益。可用 `grep '^{' "$WORK/profile.log"` 提取。

| 运行到哪一步 | 请提供的数据 | 下一轮如何使用 |
| --- | --- | --- |
| 编译、加载或运行中断 | 实际执行的命令、代码提交号、环境版本，以及首个报错的上下文或完整 traceback。编译失败发 `build.log`，用例失败发对应的 `compact.log`、`tail.log` 或 `profile.log` | 先复现最早失败的步骤；OOM 时结合卡容量、空闲显存和失败的 case 判断分配位置 |
| 精度检查失败 | 发失败用例的完整日志，包括 case、seed、dtype、scale、`check`、`max_abs_error`、`failures` 和容差。默认参数也可用原命令还原 | 区分 CANN 对 FP32、候选对 FP32、候选对 CANN 三种差异；若仅 tail 失败，优先定位有效 top-k 边界、掩码和页地址 |
| 精度通过，已测性能 | 发三个用例日志，以及同一张卡上 CANN、候选各自的原始 `op_summary*.csv`（保留表头、列单位和采集目录）。注明计时期间是否有其它负载 | 用同组逐次样本看收益和抖动，再用两版核名、Task Duration 及 AIC/AIV 流水数据决定下一组对照实验 |
| 合成测试与现场 4.0479 ms 差距大 | 补现场目标算子的原始 CSV 表头和对应行。若能读取元数据，再附 Q dtype、scale、两个请求的 Q 累计结束位置、各自 KV 长度，以及各请求每行有效 top-k 数和触达逻辑页数的 min/p50/max | 按真实长度、尾部和页访问分布调整复现用例，再比较页表复用与搬运开销 |

**打包命令**可在任一个阶段运行。沿用前面的 `WORK`；若重新开了 shell，先把 `WORK` 设为构建时打印的测试目录，并激活同一 Python 环境。仅在编译失败时，在下面的命令前运行 `export INCLUDE_BUILD_LOG=1`。

```bash
(
  cd "${WORK:?请将 WORK 设为本轮测试目录}" || exit 1
  {
    git -C src rev-parse HEAD
    python --version
    python -m pip list --format=freeze | grep -Ei '^(torch|torch[-_]npu|vllm|vllm[-_]ascend)==' || true
    if [ -f "${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}/version.cfg" ]; then
      cat "${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}/version.cfg"
    fi
  } > versions.txt
  files=(versions.txt)
  for log in npu.txt compact.log tail.log profile.log; do
    if [ -f "$log" ]; then files+=("$log"); fi
  done
  if [ "${INCLUDE_BUILD_LOG:-0}" = 1 ] && [ -f build.log ]; then files+=(build.log); fi
  for dir in msprof-cann msprof-candidate; do
    if [ -d "$dir" ]; then
      while IFS= read -r -d '' csv; do files+=("$csv"); done < <(find "$dir" -type f -name 'op_summary*.csv' -print0)
    fi
  done
  tar -czf a2-qsfa-results.tar.gz "${files[@]}"
  tar -tzf a2-qsfa-results.tar.gz
  printf '请上传 %s/a2-qsfa-results.tar.gz\n' "$PWD"
)
```

随包消息可以直接复制下面四行。已由日志记录的参数只需注明「按文档默认」。后续每轮沿用同一张卡、相同输入和计时参数，在新测试目录保存对应提交的结果，便于逐版比较。

```text
A2 单算子第 __ 轮，请继续优化。提交号 __（或见 versions.txt）。
环境：卡型 __，驱动 __，CANN __，容器镜像/tag __，同卡其它负载 __。
命令：按文档默认 / 实际改动 __。数据来源：合成 profile / 现场 trace。
结果：全部通过 / 首个失败用例或步骤 __；附件或日志链接 __。
```
