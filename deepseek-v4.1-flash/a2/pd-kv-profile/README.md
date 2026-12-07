# 单机 A2 · DeepSeek-V4.1-Flash W4A8 减层 PD 与 DRAM 池化验证

**状态：待 A2 实机验证。** 目标是在一台 8 卡 A2 上，让两个独立的 TP4 引擎分别做 Prefill 和 Decode，使用真实 W4A8 权重、Mooncake DRAM 池和原生 P→D 搬运，核对单请求的调度、池读写、跨卡拉取和生成时序。首选 8 × 64 GiB HCCS。该用例验证数据通路。减层会改变 logits、每步计算量和排队情况，测试结果不代表完整模型的精度、吞吐或端到端延迟。

官方 W4A8 PD 示例为双机，P 用 DP2/TP1/PCP4，D 用 DP8/TP1。本用例在同一台机器为 P、D 分别配置 DP1/TP4/PCP1，采用 A2 的 `quantization=ascend` 和 Mooncake Store 的 `ascend` 协议，关闭 SSD、DSpark、图模式和本地前缀复用以便归因。以下示例只在本机回环地址开放 HTTP 服务。[官方 A2 指南第 5.4 节](https://github.com/vllm-project/vllm-ascend/blob/ca2ba6904ef57794bf30d0b93d1812ec4b126820/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md) · [950DT 复现用例](../../950dt/pd-kv-profile/README.md)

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

使用兼容的 A2 torch-npu、CANN、Mooncake、vLLM 和已编译的 vllm-ascend。记录镜像及软件版本。本用例以计时分支 `a036190b` 为准，沿用上一轮的 vLLM `62d4bc3c` 接口；若用其他镜像，先核对 CLI 与扩展 ABI。下面各段 Bash 在同一 shell 运行。模型与 configs 仓库应已在容器内可读，设置实际路径及用于 HCCL 的网卡地址。

```bash
export MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017-w4a8
export CONFIG_REPO=/path/to/vllm-ascend-configs
export NIC_NAME=your_nic NODE_IP=your_node_ip
export KEEP=26
set -euo pipefail
export RUN=$(mktemp -d /tmp/dsv41-a2-kv.XXXXXX)
cd "$RUN"
git clone --branch kv-stage-profile https://github.com/31-ryougishiki/vllm-ascend.git src
git -C src checkout --detach a036190bb620c480d94f9664c7095c3925b855d8
installed=$(python3 -c 'import importlib.util; print(next(iter(importlib.util.find_spec("vllm_ascend").submodule_search_locations)))')
mkdir overlay
cp -aL "$installed" overlay/vllm_ascend
git -C src diff --name-only ca2ba690 HEAD -- vllm_ascend/ | while IFS= read -r file; do
    install -D -m 0644 "src/$file" "overlay/$file"
done
export PYTHONPATH="$RUN/overlay:$RUN/src:${PYTHONPATH:-}"
export VIEW="$RUN/w4a8-L$KEEP"
export RECIPE="$CONFIG_REPO/deepseek-v4.1-flash/950dt/pd-kv-profile"
```

建议将原权重挂载为只读。以下生成独立的模型视图。只写新目录的 config.json，其他文件用软链接复用，包括 ModelSlim 描述、分片索引、Engram 和 tokenizer。遇到不同结构的 checkpoint 就停止，先核对版本。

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

下面的实验补丁只改 RUN/overlay。第一处过滤主干的高编号权重，保留原 loader 对其他参数的校验，MTP 继续走已有跳过逻辑。加载迭代器仍可能打开完整分片，因此读取时间与磁盘用量不会按层数同比下降。第二处给 Mooncake 的两个原生批量接口补上计时和逐 key 状态。此前的分支只在 Memcache 原生接口上提供 `pool.get/put`，不能用 Memcache 的计数器验收 Mooncake。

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
backend = base / "distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py"
anchor = "from mooncake.store import ReplicateConfig"
change(backend, anchor, "from vllm_ascend.distributed.kv_transfer import stage_timing\n" + anchor)
helper = base / "distributed/kv_transfer/stage_timing.py"
with helper.open("a") as f:
    f.write('''

def mooncake_batch(stage, method, keys, addrs, sizes, *args):
    begin = start()
    if begin is None:
        return method(keys, addrs, sizes, *args)
    try:
        result = method(keys, addrs, sizes, *args)
    except Exception:
        finish(begin, stage, status="exception", backend="mooncake")
        raise
    end = time.perf_counter_ns()
    codes = list(result)
    finish(begin, stage, end=end, backend="mooncake", bytes=sum(map(sum, sizes)),
           keys=len(keys), results=len(codes), failed=sum(int(c) < 0 for c in codes))
    return codes
''')
for stage, method, args in [
    ("put", "batch_put_from_multi_buffers", "keys, addrs, sizes, config"),
    ("get", "batch_get_into_multi_buffers", "keys, addrs, sizes"),
]:
    old = f"res = self.store.{method}({args})"
    change(backend, old, f'res = stage_timing.mooncake_batch("pool.{stage}", self.store.{method}, {args})')
PY
python3 -m compileall -q "$RUN/overlay/vllm_ascend"
python3 -c 'from vllm_ascend.distributed.kv_transfer import stage_timing; print(stage_timing.__file__); assert hasattr(stage_timing,"mooncake_batch")'
```

## 2. 在单机启动 DRAM 池、D、P 和代理

P 的四个 rank 各贡献 1 GB 主机 DRAM 作为起步配置，D 贡献 0。SSD 关闭。压测时若出现驱逐，应记录池容量和错误，扩大后单独重测。启动前确认端口和八张卡可用；用新 RUN 保存每次结果。下列命令使用 4,096 上下文和每端 4 个序列先跑通。P/D 使用相同的 block size、哈希种子和模型路径。

```bash
cd "$RUN"
case_pids="$RUN/services.pids"
export PYTHONHASHSEED=0 VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ASCEND_KV_STAGE_TIMING=1 VLLM_ASCEND_KV_TRACE_PREFIX=dsvtrace-
export VLLM_LOGGING_CONFIG_PATH="$RECIPE/logging.json"
export VLLM_HOST_IP="$NODE_IP" HCCL_IF_IP="$NODE_IP" GLOO_SOCKET_IFNAME="$NIC_NAME"
export HCCL_SOCKET_IFNAME="$NIC_NAME" TP_SOCKET_IFNAME="$NIC_NAME"
export HCCL_INTRA_ROCE_ENABLE=1 HCCL_BUFFSIZE=512 HCCL_CONNECT_TIMEOUT=1200 HCCL_EXEC_TIMEOUT=3600
export VLLM_ENGINE_READY_TIMEOUT_S=36000 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export no_proxy="127.0.0.1,localhost,$NODE_IP"
python3 - <<'PY'
import json, os
from pathlib import Path
for role, segment, buf in [("P","1GB","256MB"),("D","0","0")]:
    cfg = dict(metadata_server="P2PHANDSHAKE", protocol="ascend", device_name="",
               master_server_address=os.environ["NODE_IP"]+":50088", global_segment_size=segment,
               local_buffer_size=buf, enable_ssd_offload=False, tenant_id="default")
    Path(f"pool-{role}.json").write_text(json.dumps(cfg))
    side = "kv_producer" if role == "P" else "kv_consumer"
    port = 26010 if role == "P" else 27010
    topology = {"prefill":{"dp_size":1,"tp_size":4},"decode":{"dp_size":1,"tp_size":4}}
    pd = dict(kv_connector="MooncakeHybridConnector", kv_role=side, kv_port=port,
              kv_connector_extra_config=topology)
    store = dict(kv_connector="AscendStoreConnector", kv_role=side, kv_connector_extra_config={
        "backend":"mooncake","use_layerwise":False,"lookup_rpc_port":"0"})
    Path(f"kv-{role}.json").write_text(json.dumps(dict(kv_connector="MultiConnector",kv_role=side,
        engine_id=role,kv_port=port,kv_load_failure_policy="fail",kv_connector_extra_config={"connectors":[pd,store]})))
PY
mooncake_master --port 50088 --default_kv_lease_ttl 11000 --client_ttl=120 >master.log 2>&1 & master=$!
printf '%s %s\n' master "$master" >>"$case_pids"
# 确认 master 进程成功监听后再启动 D
python3 - <<'PY'
import os,socket,time
for _ in range(60):
    try:
        with socket.create_connection((os.environ["NODE_IP"],50088),timeout=1):
            break
    except OSError:
        time.sleep(1)
else:
    raise SystemExit("Mooncake master 未就绪，查看 master.log")
PY
serve_role() {
    local role=$1 cards=$2 api=$3 rpc=$4 host_range=$5 npu_range=$6
    shift 6
    export ASCEND_RT_VISIBLE_DEVICES="$cards" MOONCAKE_CONFIG_PATH="$RUN/pool-$role.json"
    export HCCL_HOST_SOCKET_PORT_RANGE="$host_range" HCCL_NPU_SOCKET_PORT_RANGE="$npu_range"
    export VLLM_RPC_BASE_PATH="$RUN/rpc-$role"
    mkdir -p "$VLLM_RPC_BASE_PATH"
    exec vllm serve "$VIEW" --host 127.0.0.1 --port "$api" --served-model-name dsv41 \
      --data-parallel-size 1 --data-parallel-address "$NODE_IP" --data-parallel-rpc-port "$rpc" \
      --tensor-parallel-size 4 --enable-expert-parallel --language-model-only \
      --quantization ascend --tokenizer-mode deepseek_v41 --trust-remote-code --seed 1024 \
      --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' --safetensors-load-strategy lazy \
      --max-model-len "${MAX_LEN:-4096}" --max-num-seqs "${MAX_SEQS:-4}" --block-size 128 \
      --enforce-eager --no-async-scheduling --no-enable-prefix-caching --gpu-memory-utilization 0.90 \
      --kv-transfer-config "$(cat "$RUN/kv-$role.json")" "$@"
}
wait_http() {
    local pid=$1 url=$2
    for ((i=0; i<600; i++)); do
        kill -0 "$pid" 2>/dev/null || return 1
        if curl --noproxy '*' -fsS --max-time 3 "$url" >/dev/null 2>&1; then return 0; fi
        sleep 3
    done
    return 1
}
serve_role D 4,5,6,7 29620 29623 58700-58763 58800-58863 \
    --max-num-batched-tokens 512 --no-swa-bounded-replay \
    --additional-config '{"enable_flashcomm1":false,"scheduler_config":{"recompute_scheduler_enable":true}}' >D.log 2>&1 & dec=$!
printf '%s %s\n' dec "$dec" >>"$case_pids"
wait_http "$dec" http://127.0.0.1:29620/health
serve_role P 0,1,2,3 29610 29613 58500-58563 58600-58663 \
    --max-num-batched-tokens 512 --swa-bounded-replay \
    --additional-config '{"enable_flashcomm1":false}' >P.log 2>&1 & pre=$!
printf '%s %s\n' pre "$pre" >>"$case_pids"
wait_http "$pre" http://127.0.0.1:29610/health
python3 -u "$RUN/src/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py" \
    --trace-kv-requests --host 127.0.0.1 --port 29630 --prefiller-hosts 127.0.0.1 \
    --prefiller-ports 29610 --decoder-hosts 127.0.0.1 --decoder-ports 29620 >proxy.log 2>&1 & proxy=$!
printf '%s %s\n' proxy "$proxy" >>"$case_pids"
wait_http "$proxy" http://127.0.0.1:29630/healthcheck
grep "KV_PROFILE_CHECKPOINT layers=$KEEP" D.log P.log
npu-smi info
```

检查两端均有四个 worker 的层数标记和正常的模型加载记录。任一端 OOM 时保留启动日志、卡占用和失败的位置，停止本轮进程。26 层权重加载阶段 OOM 可以用 `KEEP=22` 在新 RUN 重新生成视图并单独记结果；Engram 主机分配失败时优先核查主机 DRAM、容器限制和共享内存。若 22 层也不满足条件，记录容量阻塞。

## 3. 三组请求及自动验收

在同一 RUN 目录运行以下代码。冷请求写入公共前缀，热请求在同一命名空间复用它并新增 386 个 token，第三组以新 cache_salt 回放目标热请求，作为零命中对照。每次启动脚本都会使用新 salt。只有目标热请求打开 SSE。减层模型仍使用原词表与输出头；检查生成数、返回状态和数据路径，另记相同输入的贪心输出差异，不要求它能给出正常自然语言答案。

```bash
cat >case.py <<'PY'
import concurrent.futures, json, os, threading, time, uuid
from pathlib import Path
from urllib.request import Request, ProxyHandler, build_opener
from tokenizers import Tokenizer

prefix = int(os.getenv("PREFIX", "1024"))
clients = int(os.getenv("CLIENTS", "1"))
assert prefix > 0 and prefix % 128 == 0 and 1 <= clients <= 64
assert prefix + 386 + 8 <= int(os.getenv("MAX_LEN", "4096"))
uid = uuid.uuid4().hex
out = Path("case-" + uid)
out.mkdir()
tok = Tokenizer.from_file(str(Path(os.environ["VIEW"]) / "tokenizer.json"))
unit = tok.encode(" The archive contains a record of each meeting.", add_special_tokens=False).ids
base = (unit * (1 + prefix // len(unit)))[:prefix]
salt = uuid.uuid4().hex
gate = threading.Barrier(clients)
def run(phase, lane=0):
    traced = phase != "warm" or lane == 0
    rid = ("dsvtrace-" if traced else "peer-") + f"{uid}-{phase}-{lane}"
    suffix = [101,102] if phase == "cold" else [1000+lane] + [2000+lane]*385
    stream = phase == "warm" and lane == 0
    request = dict(model="dsv41", prompt=base+suffix, return_token_ids=True, temperature=0,
                   ignore_eos=True, max_tokens=1 if phase=="cold" else 8, stream=stream,
                   cache_salt=uuid.uuid4().hex if phase=="control" else salt)
    if stream:
        request["stream_options"] = {"include_usage":True}
    message = Request("http://127.0.0.1:29630/v1/completions", data=json.dumps(request).encode(),
                      headers={"Content-Type":"application/json", "X-Request-Id":rid})
    events = []
    def mark(name):
        events.append(dict(stage="client."+name, request_id=rid, pid=os.getpid(),
                           tid=threading.get_native_id(), start_ns=time.perf_counter_ns(), duration_ns=0))
    if phase == "warm":
        gate.wait(timeout=60)
    mark("send")
    ids = []
    usage = {}
    with build_opener(ProxyHandler({})).open(message, timeout=1800) as reply:
        mark("headers")
        if stream:
            done = False
            for line in reply:
                if not line.startswith(b"data:"):
                    continue
                body = line[5:].strip()
                if body == b"[DONE]":
                    done = True
                    mark("done")
                    break
                data = json.loads(body)
                assert data["id"] in (rid,"cmpl-"+rid)
                usage = data.get("usage") or usage
                for choice in data.get("choices",[]):
                    new = choice.get("token_ids") or []
                    if new and not ids:
                        mark("first_token")
                    ids.extend(new)
            assert done
        else:
            data = json.load(reply)
            assert data["id"] in (rid,"cmpl-"+rid)
            ids, usage = data["choices"][0]["token_ids"], data["usage"]
    mark("close")
    assert usage["prompt_tokens"] == len(request["prompt"])
    assert usage["completion_tokens"] == len(ids) == request["max_tokens"]
    if stream:
        (out/"client.jsonl").write_text("".join(json.dumps(e)+"\n" for e in events))
    return dict(rid=rid, phase=phase, tokens=ids, usage=usage,
                start=events[0]["start_ns"], end=events[-1]["start_ns"])

logs = {r:Path(r+".log") for r in ("P","D","proxy")}
offsets = {r:p.stat().st_size for r,p in logs.items()}
cold = run("cold")
# 写入线程异步运行。等冷请求的源端 PUT 成功，避免把尚未写完误报为热轮 miss。
def read_events(role):
    found = []
    with logs[role].open("rb") as f:
        f.seek(offsets[role])
        for line in f:
            _, sep, payload = line.partition(b"KV_STAGE ")
            if sep and payload.lstrip().startswith(b"{") and line.endswith(b"\n"):
                found.append(json.JSONDecoder().raw_decode(payload.decode().lstrip())[0])
    return found
def belongs(e, rid):
    root = "cmpl-" + rid
    return any(k == rid or k == root or k.startswith(root+"-")
               for k in [e.get("request_id") or "", e.get("remote_request_id") or "", *e.get("request_ids",[])])
def native_ok(e):
    return (e.get("backend") == "mooncake" and e.get("failed") == 0 and
            e.get("keys",0) > 0 and e.get("results") == e["keys"] and e.get("bytes",0) > 0)
for i in range(60):
    if any(e["stage"]=="pool.put" and belongs(e,cold["rid"]) and native_ok(e) for e in read_events("P")):
        break
    time.sleep(1)
else:
    raise RuntimeError("冷请求未观察到成功的 Mooncake PUT")
time.sleep(2)
with concurrent.futures.ThreadPoolExecutor(max_workers=clients) as ex:
    warm = list(ex.map(lambda n:run("warm",n),range(clients)))
control = run("control")
time.sleep(2)
rows = [cold,*warm,control]
(out/"responses.json").write_text(json.dumps(rows,indent=2))
peak = max(sum(x["start"]<=r["start"]<x["end"] for x in warm) for r in warm)
errors = []
if peak != clients:
    errors.append(f"客户端在途峰值 {peak}/{clients}")
events = {r:read_events(r) for r in logs}
for row in rows:
    rid, phase = row["rid"], row["phase"]
    p = [e for e in events["P"] if belongs(e,rid)]
    d = [e for e in events["D"] if belongs(e,rid)]
    hits = [e["hit_tokens"] for e in p if e["stage"]=="scheduler.pool_lookup"]
    expected = prefix if phase=="warm" else 0
    if max(hits,default=-1) != expected:
        errors.append(f"{rid}: hits={hits}, expected={expected}")
    calls = [e for e in d if e["stage"]=="pd.npu_to_npu"]
    if len({e["pid"] for e in calls})!=4 or any(e.get("result")!=0 or e.get("bytes",0)<=0 for e in calls):
        errors.append(f"{rid}: four successful D ranks required")
    reads = [e for e in p if e["stage"]=="pool.get"]
    if phase=="warm" and not reads:
        errors.append(f"{rid}: missing DRAM GET")
    if phase!="warm" and reads:
        errors.append(f"{rid}: unexpected DRAM GET")
    if any(not native_ok(e) for e in p if e["stage"] in ("pool.get","pool.put")):
        errors.append(f"{rid}: invalid native pool result")
    if any(e.get("status")=="exception" for e in p+d):
        errors.append(f"{rid}: stage exception")
target = warm[0]["rid"]
required = {"P":{"scheduler.pool_lookup","scheduler.build_connector_meta","worker.execute_model","pool.get","pool.put"},
            "D":{"pd.queue","pd.npu_to_npu","scheduler.build_connector_meta","worker.execute_model","worker.sample_tokens"},
            "proxy":{"proxy.receive","proxy.assign_and_prefill","proxy.decode_first_chunk","proxy.request_lifetime"}}
for role, names in required.items():
    missing = names - {e["stage"] for e in events[role] if belongs(e,target)}
    if missing:
        errors.append(f"{role}: target missing {sorted(missing)}")
summary = dict(target=target, clients=clients, peak=peak, prefix=prefix, errors=errors,
               same_greedy_tokens=(warm[0]["tokens"]==control["tokens"]))
(out/"summary.json").write_text(json.dumps(summary,indent=2))
print(out, json.dumps(summary))
if errors or not summary["same_greedy_tokens"]:
    raise SystemExit(2)
PY
python3 case.py
```

每次保留 case 目录、P/D/proxy 日志、两个 pool JSON、启动参数、镜像和 `npu-smi info`。从该轮 summary.json 取 target，导出 Perfetto 时间线：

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
| 热读及尾部增量写 | 1 客户端，1,410 输入，复用前 1,024 token | P 查询命中 1,024，Mooncake GET 和尾部 PUT 均成功，D 四 rank 拉取成功，目标输出 8 token |
| 隔离对照 | 与热请求相同输入，换新 salt | 外部命中 0，热轮与对照的生成 ID 单独比较。若不一致，保留输入与 token；用相同新 salt 策略重复零命中对照，区分计算波动与热缓存差异 |
| 并发和较长输入 | 先 `PREFIX=2048 CLIENTS=4 python3 case.py`；确认后在新一轮启动前增加 MAX_LEN、MAX_SEQS | 可依次测试 8,192×16、16,384×32、32,256×64（数字为共享前缀和客户端数，每条再加 386 个独立后缀 token）。对应 MAX_LEN 至少为 8,586、16,778、32,650；最后一档可用 32,768/32。每档先验证剩余 KV 池容量，记录实际在途峰值、waiting/running 和逐请求返回状态 |
| 失败或测量缺口 | 任一层数标记缺失、池错误、PD 负返回、缺 rank、缓存命中或 token 不符 | 保留记录并区分部署失败、数据通路失败和输出差异。单看 HTTP 200 或主机端查到 key 都不足以验收 |

按目标 ID 查 `pool.queue`、`pool.npu_ready_wait`、`pool.get/put`、`pd.queue`、`pd.npu_to_npu` 和 worker 事件。原生池接口的结束时间取在返回后；表中应记录各 rank 的字节数、单次调用延迟及并发窗口。worker 记录共享批次的主机调用时间。若需要设备 DMA 或内核起止，另用对应流/通信后端的设备 profiler。客户端 TTFT 从 `client.send` 到首个非空 token 事件，端到端取到 `client.close`。注明层数、冷热、并发和有效样本数后再报告 P50/P95。

扩容上下文需重启引擎；只停止本轮 shell 启动的进程，等待卡与注册内存实际释放再开下一轮。以下命令在保有本轮 PID 变量的原 shell 执行；若中途退出，services.pids 记录了已启动角色的 PID，先核对进程命令行及工作目录：

```bash
for pid in "${proxy:-}" "${pre:-}" "${dec:-}" "${master:-}"; do
    if [[ -n "$pid" ]]; then kill -TERM "$pid" 2>/dev/null || true; fi
done
wait || true
npu-smi info
```
