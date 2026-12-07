# 单机 A2 · DeepSeek-V4.1-Flash W4A8 减层 PD 与 DRAM 池化验证

**状态：26 层 4P+4D 已在 8 × 64 GiB 910B3 上启动；本版 Memcache 冷写、热读和 P→D 数据校验待实机验证。** 目标是在一台 8 卡 A2 上，让两个独立的 TP4 引擎分别做 Prefill 和 Decode，使用真实 W4A8 权重、Memcache DRAM 池和原生 P→D 搬运，核对单请求的调度、池读写、跨卡拉取和生成时序。首选 8 × 64 GiB HCCS。该用例验证数据通路。减层会改变 logits、每步计算量和排队情况，测试结果不代表完整模型的精度、吞吐或端到端延迟。

本例沿用成功配置的两个连接器：MooncakeHybridConnector 从 P 向 D 搬运 KV；AscendStoreConnector（backend=memcache、use_layerwise=false）访问主机 DRAM 池。P、D 都是 DP1/TP4/PCP1。HTTP 推理端口仅监听回环地址，Memcache MetaService 使用节点 IP。此前用 Mooncake Store 在该 A2 上观察到的 PUT 失败和 HCCS 建链错误属于另一池后端；P→D 拉取仍需单独验收。[950DT Memcache 复现用例](../../950dt/pd-kv-profile/README.md) · [上游 Memcache 配置说明](https://github.com/vllm-project/vllm-ascend/blob/ca2ba6904ef57794bf30d0b93d1812ec4b126820/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#scenario-2-memcache-backend)

用户提供的 W8A8 示例使用 V1 runner、DSpark 和多 DP。本例保留 W4A8 减层、V2 worker 计时和 DP1 拓扑，关闭 DSpark、本地前缀复用与 SSD，以便归因。现场给出的 mmc-local-standalone.conf 使用 device_rdma；本例按提供的流程启动 MetaService，并在 P/D worker 中使用该文件。

## 为什么保留前 26 层

在 Eco-Tech 的 1017 W4A8 权重中，原模型有 40 个主干层。81 个编号权重分片合计约 302.94 GiB，另有约 189.42 GiB 的 Engram 文件。编号分片包含辅助权重，实际 HBM 还受按 rank 分片、量化重排、工作区及 KV 预留影响。8 × 64 GiB 分为两组后，每个角色的 HBM 物理上限为 256 GiB。Engram 卸载到主机也要为两个角色预留 DRAM、共享内存和池段。开始前记录 `npu-smi info`、`free -h`、`df -h /dev/shm` 和容器内存限制；32 GiB/卡机型不能直接套用本用例的容量假设。[W4A8 权重及文件](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4.1-Flash-1017-w4a8/files)

| 配置 | 保留的原始层编号 | 能覆盖的通路 |
|---|---|---|
| 26 层，首选 | 0–25，不重编号 | KV 源层 2/8/14/20；索引源层 2/8/14/20/24；候选源层 20；第 24 层使用候选过滤，第 25 层复用选择结果；Engram 1/14 |
| 22 层，容量回退 | 0–21，不重编号 | 保留上述四个 KV 源、候选源 20 和一个后续消费者；不覆盖第 24 层的候选过滤 |
| 40 层，独立参照 | 全部 | 需要时先在 8 卡上测试单份模型；双角色整模须另外验证容量。单引擎完成请求不能证明 P→D 拉取 |

按公开 weight_map，选取保留层、embedding、norm 和 head 涉及的编号分片并去重，26 层涉及 51 个分片（196.94 GiB），22 层涉及 43 个（164.96 GiB）。这是相关整分片的文件大小，可能包括同分片上已跳过的张量，也未计入 Engram 独立文件、TP 复制、工作区和 KV。实际容量以各 rank 加载后的 HBM 峰值为准。

保留 embedding、末端 norm、lm head、每个保留层的全部专家、原量化参数及 Engram。前缀层从不读取被删除的高编号源层。只改层数可能让 loader 尝试写入不存在的参数，还要裁剪拓扑配置并在加载器入口跳过高编号层。P/D 必须使用相同模型视图。降低 max-model-len 仅能帮助控制 KV 等开销，不能减少主干权重。[拓扑与加载器](https://github.com/31-ryougishiki/vllm-ascend/blob/a036190bb620c480d94f9664c7095c3925b855d8/vllm_ascend/models/deepseek_v41/model.py#L607)

## 1. 在 A2 容器内准备副本

使用兼容的 A2 torch-npu、CANN、Mooncake TransferEngine、memcache-hybrid、memfabric-hybrid、vLLM 和已编译的 vllm-ascend。记录镜像及软件版本。本用例以计时分支 `kv-stage-profile` 的提交 `a036190b` 为准，沿用上一轮的 vLLM `62d4bc3c` 接口；若用其他镜像，先核对 CLI 与扩展 ABI。下面各段 Bash 在同一 shell 运行。模型与 configs 仓库应已在容器内可读，设置实际路径及用于 HCCL 的网卡地址。

```bash
export MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017-w4a8
export CONFIG_REPO=/path/to/vllm-ascend-configs
export NIC_NAME=your_nic NODE_IP=your_node_ip
export KEEP=26
set -euo pipefail
export RUN=$(mktemp -d /tmp/dsv41-a2-kv.XXXXXX)
cd "$RUN"
# 无外网时将 SOURCE_REPO 设成预先带入的 Git 仓库或 bundle（含以下两个提交）
git clone --branch kv-stage-profile "${SOURCE_REPO:-https://github.com/31-ryougishiki/vllm-ascend.git}" src
git -C src checkout --detach a036190bb620c480d94f9664c7095c3925b855d8
installed=$(python3 -c 'import importlib.util; print(next(iter(importlib.util.find_spec("vllm_ascend").submodule_search_locations)))')
mkdir overlay
cp -aL "$installed" overlay/vllm_ascend
# 将计时差异应用到镜像的已安装包副本，保留该镜像自带的原生库和其它改动
export A2_RECIPE="$CONFIG_REPO/deepseek-v4.1-flash/a2/pd-kv-profile"
git -C src diff ca2ba690 HEAD -- vllm_ascend/ ':(exclude)vllm_ascend/models/deepseek_v41/mixed_quant_attention.py' >timing.patch
if git -C overlay apply --check "$RUN/timing.patch" 2>patch-check.log; then
    git -C overlay apply "$RUN/timing.patch"
else
    # 远程 nightly 镜像 d610a1b5 的导入和环境变量注册上下文不同。
    # 先检查两个补丁全部适用，再在该副本中应用；保留镜像中其他功能。
    opts=(-C1 --exclude=vllm_ascend/envs.py --exclude=vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py)
    git -C overlay apply --check "${opts[@]}" "$RUN/timing.patch"
    git -C overlay apply --check "$A2_RECIPE/d610a1b5-context.patch"
    git -C overlay apply "${opts[@]}" "$RUN/timing.patch"
    git -C overlay apply "$A2_RECIPE/d610a1b5-context.patch"
fi
export PYTHONPATH="$RUN/overlay:$RUN/src:${PYTHONPATH:-}"
export VIEW="$RUN/w4a8-L$KEEP"
export RECIPE="$CONFIG_REPO/deepseek-v4.1-flash/950dt/pd-kv-profile"
```

容器内先用 realpath -e 检查 MODEL_DIR 及其软链目标均已挂载。建议将原权重挂载为只读。以下生成独立的模型视图。只写新目录的 config.json，其他文件用软链接复用，包括 ModelSlim 描述、分片索引、Engram 和 tokenizer。遇到不同结构的 checkpoint 就停止，先核对版本。

```bash
python3 - <<'PY'
import json, os, re
from pathlib import Path
src = Path(os.environ["MODEL_DIR"]).resolve()
out = Path(os.environ["VIEW"])
keep = int(os.environ["KEEP"])
assert keep in (22, 26)
cfg = json.loads((src / "config.json").read_text())
t = cfg["text_config"]
assert cfg["model_type"] == "deepseek_v41" and cfg["quantization_config"]["quant_method"] == "ascend"
assert t["num_hidden_layers"] == 40 and t["candidate_source_layer_id"] == 20
assert t["kv_source_layer_ids"] == [2, 8, 14, 20] and t["engram_layer_ids"] == [1, 14]
assert t["index_source_layer_ids"] == [2, 8, 14, 20, 24, 28, 32, 36]
desc = json.loads((src / "quant_model_description.json").read_text())
assert all("W4A8" in desc[f"layers.{i}.ffn.experts.0.w1.weight"] for i in range(keep))
index = json.loads((src / "quant_model_weights.safetensors.index.json").read_text())["weight_map"]
assert all((src / f).is_file() for f in set(index.values()))
assert all((src / name).is_file() for name in ["tokenizer.json", "optional/quarot.safetensors"])
for i in t["engram_layer_ids"]:
    assert (src / f"quant_model_weights-engram-{i}.safetensors").is_file()
    assert (src / f"quant_model_weights-engram-extra-{i}.safetensors").is_file()
assert {int(m[1]) for k in index if (m := re.match(r"layers\.(\d+)\.", k))} >= set(range(40))
t["kv_profile_source_layers"] = 40
t["num_hidden_layers"] = keep
t["compress_ratios"] = t["compress_ratios"][:keep]
t["index_source_layer_ids"] = [i for i in t["index_source_layer_ids"] if i < keep]
t["num_nextn_predict_layers"] = 0
t["dspark_target_layer_ids"] = []
out.mkdir()
for p in src.iterdir():
    if p.name != "config.json":
        (out / p.name).symlink_to(p, target_is_directory=p.is_dir())
(out / "config.json").write_text(json.dumps(cfg, indent=2))
print(out, "layers", keep, "KV", t["kv_source_layer_ids"], "index", t["index_source_layer_ids"])
PY
```

下面的实验补丁只改 RUN/overlay。它过滤主干的高编号权重，保留原 loader 对其他参数的校验，MTP 继续走已有跳过逻辑。加载迭代器仍可能打开完整分片，因此读取时间与磁盘用量不会按层数同比下降。原计时分支已对 Memcache 的 batch_put_from_layers / batch_get_into_layers 埋点，按请求记录方向、key 数、字节数及失败 key 数。

```bash
python3 - <<'PY'
import os
from pathlib import Path
base = Path(os.environ["RUN"]) / "overlay/vllm_ascend"
def change(path, old, new):
    s = path.read_text()
    if s.count(old) != 1:
        raise RuntimeError(f"{path}: 请核对固定基线或使用新副本")
    path.write_text(s.replace(old, new))
model = base / "models/deepseek_v41/model.py"
anchor = "        for name, loaded_weight in weights:\n            spec_layer = "
change(model, anchor, '''        limit = self.config.num_hidden_layers
        reduced = getattr(self.config, "kv_profile_source_layers", None) == 40
        if reduced:
            assert limit in (22, 26) and len(self.model.layers) == limit  # PP1
            print(f"KV_PROFILE_CHECKPOINT layers={limit} role=target", flush=True)
        for name, loaded_weight in weights:
            raw = name.removeprefix("model.")
            if reduced and raw.startswith("layers.") and int(raw.split(".", 2)[1]) >= limit:
                continue
            spec_layer = ''')
PY
python3 -m compileall -q "$RUN/overlay/vllm_ascend"
python3 -c 'from vllm_ascend.distributed.kv_transfer import stage_timing; print(stage_timing.__file__); assert hasattr(stage_timing,"memcache_batch")'
```

## 2. 在单机启动 DRAM 池、D、P 和代理

[MetaService 模板](memcache/meta.conf.in) 沿用成功配置的端口：MetaService 为节点 IP:5000，配置存储为同一 IP:6000，Prometheus 为 http://节点IP:7000/metrics。P 和 D 共用同一个 MMC_LOCAL_CONFIG_PATH。[启动脚本](start-services.sh) 在第 1 节的同一 Bash 中用 source 执行，保留验收需要的环境和停止服务需要的 PID。建议给本次验收使用独立 MetaService；若复用共享服务，其他作业也会增加全局计数器；下面的命令会启动新的实例，应在三个端口空闲时运行。MetaService 与独立的池容量提供进程是不同组件；若成功环境另启了后者，也要保持相同的启动方式和 DRAM 配额。

[LocalService 模板](memcache/mmc-local-standalone.conf.in) 已按用户成功配置收录。启动时仅将两个模板里的 <META_SERVICE_IP> 替换为 NODE_IP。world_size=256 是允许加入的 LocalService 数量上限，DRAM 初始量为 20GB、上限为 1024GB，SSD 关闭。启动脚本保留 PYTHONHASHSEED=0，将 Memcache 的 lib 加到 LD_LIBRARY_PATH，并通过 MMC_LOCAL_CONFIG_PATH 给两端传入同一文件。按每个 worker 均注册并贡献 20GB 估算，八个进程合计约 160GB，主机还需为两份减层模型的 Engram 等留出空间；实际池容量以 MetaService 注册信息为准。

**本例的设备传输协议为 device_rdma，依赖 NPU RoCE。** 启动前用 hccn_tool 检查参与卡的设备 IP、链路和对端可达性。远程 910B3 的上次记录中，八张卡均未配置 NPU RoCE 地址；应先配置并验证 RoCE，或在已具备 RoCE 的 A2 运行。设置 HCCL_INTRA_ROCE_ENABLE=1、改宿主网卡 IP 或 MetaService 健康检查通过，都不能代替这项条件。

```bash
for dev in {0..7}; do hccn_tool -i "$dev" -ip -g; done
# 确认八张卡 RoCE 均已就绪后执行
source "$A2_RECIPE/start-services.sh"

```

远程 0.34.0 镜像由模型类型自动选择 deepseek_v41 tokenizer，启动日志应能确认。该镜像的关闭本地前缀缓存参数为 --disable-prefix-caching；其他镜像以 vllm serve --help=all 为准。DP1/PCP1 使用 dp_shared_memory=false。

检查两端均有四个 worker 的层数标记和正常的模型加载记录。任一端 OOM 时保留启动日志、卡占用和失败的位置，停止本轮进程。26 层权重加载阶段 OOM 可以用 `KEEP=22` 在新 RUN 重新生成视图并单独记结果；Engram 主机分配失败时优先核查主机 DRAM、容器限制和共享内存。若 22 层也不满足条件，记录容量阻塞。

## 3. 三组请求及自动验收

在同一 RUN 目录运行仓库内的 [case.py](case.py)。每阶段从 MEMCACHE_METRICS_URL 抓取前后快照，验收热轮 memcache_get_hits_dram_total 增量、各轮 SSD 命中与批量分配/读取失败增量，并按请求 ID 校验 P 端原生读写和四个 D rank 的拉取返回码。PD bytes 记录请求的长度，单独出现正字节数不足以证明拉取成功。

冷请求写入公共前缀，热请求在同一命名空间复用它并新增 386 个 token，第三组以新 cache_salt 回放目标热请求，作为零命中对照。每次启动脚本都会使用新 salt。只有目标热请求打开 SSE。减层模型仍使用原词表与输出头；检查生成数、返回状态和数据路径，另记相同输入的贪心输出差异，不要求它能给出正常自然语言答案。

```bash
python3 "$A2_RECIPE/case.py"
```

每次保留 case 目录、meta.log、P/D/proxy 日志、meta.conf、mmc-local-standalone.conf、两端的 kv JSON 和各阶段 *.memcache.prom、启动参数、镜像和 `npu-smi info`。从该轮 summary.json 取 target，导出 Perfetto 时间线：

```bash
case_dir=/path/to/this/run/case-uuid
rid=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["target"])' "$case_dir/summary.json")
python3 "$RECIPE/highload/export_kv_request_trace.py" "$rid" --prefill P.log --decode D.log \
    --proxy proxy.log --client "$case_dir/client.jsonl" --out "$case_dir/timeline.json"
```

## 4. 判据和放量顺序

| 实验 | 条件 | 预期或判定 |
|---|---|---|
| 启动 | 26 层、4P+4D、DP1/TP4 | 两端各四个 rank、同一减层视图、三个 HTTP 服务就绪。若 OOM，记录具体 rank、阶段和可用内存 |
| 冷写 | 1 客户端，1,026 输入，新 salt | P 外部命中 0，有成功 PUT，D 四 rank 实际拉取，返回 1 token |
| 热读及尾部增量写 | 1 客户端，1,410 输入，复用前 1,024 token | P 查询命中 1,024，Memcache COPY_G2L 和尾部 COPY_L2G 均成功，热轮 DRAM key 命中增量大于零，D 四 rank 拉取成功，目标输出 8 token |
| 隔离对照 | 与热请求相同输入，换新 salt | 外部命中 0，热轮与对照的生成 ID 单独比较。若不一致，保留输入与 token；用相同新 salt 策略重复零命中对照，区分计算波动与热缓存差异 |
| 并发和较长输入 | 先 `PREFIX=2048 CLIENTS=4 python3 "$A2_RECIPE/case.py"`；确认后在新一轮启动前增加 MAX_LEN、MAX_SEQS | 可依次测试 8,192×16、16,384×32、32,256×64（数字为共享前缀和客户端数，每条再加 386 个独立后缀 token）。对应 MAX_LEN 至少为 8,586、16,778、32,650；最后一档可用 32,768/32。每档先验证剩余 KV 池容量，记录实际在途峰值、waiting/running 和逐请求返回状态 |
| 失败或测量缺口 | 任一层数标记缺失、池错误、PD 负返回、缺 rank、缓存命中或 token 不符 | 保留记录并区分部署失败、数据通路失败和输出差异。单看 HTTP 200 或主机端查到 key 都不足以验收 |

按目标 ID 查 `pool.queue`、`pool.npu_ready_wait`、`pool.get/put`、`pd.queue`、`pd.npu_to_npu` 和 worker 事件。原生池接口的结束时间取在返回后；表中应记录各 rank 的字节数、单次调用延迟及并发窗口。worker 记录共享批次的主机调用时间。若需要设备 DMA 或内核起止，另用对应流/通信后端的设备 profiler。客户端 TTFT 从 `client.send` 到首个非空 token 事件，端到端取到 `client.close`。注明层数、冷热、并发和有效样本数后再报告 P50/P95。

扩容上下文需重启引擎；只停止本轮 shell 启动的进程，等待卡与注册内存实际释放再开下一轮。以下命令在保有本轮 PID 变量的原 shell 执行；若中途退出，services.pids 记录了已启动角色的 PID，先核对进程命令行及工作目录：

```bash
for pid in "${proxy:-}" "${pre:-}" "${dec:-}" "${meta:-}"; do
    if [[ -n "$pid" ]]; then kill -TERM "$pid" 2>/dev/null || true; fi
done
wait || true
npu-smi info
```
