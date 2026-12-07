# DeepSeek-V4.1-Flash 单机 PD 分离、DRAM 池化和 KV 计时

在单台 8 卡 Ascend 950DT 上，卡 0–3 做 Prefill，卡 4–7 做 Decode，两端均为 DP1/TP4。MooncakeHybridConnector 负责 P→D 拉取，AscendStoreConnector 通过 Memcache 读写 DRAM。服务端使用 V2 runner、32,768 上下文和每端 32 个序列上限。A2/A3 尚待实机验证。

实测版本为 vLLM 0.34.0（`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`）。vllm-ascend 基线为 `ca2ba690`，实验分支另含 950DT TP4 查询头适配。使用已装好匹配的 vLLM、vllm-ascend 原生扩展、Memcache/MemFabric、Mooncake 和权重的容器，本次环境为 vllm29。模型为 DeepSeek-V4.1-Flash-1017。[固定源码版本](https://github.com/31-ryougishiki/vllm-ascend/commit/a036190bb620c480d94f9664c7095c3925b855d8)

## 准备运行目录

在容器内从本 README 所在目录执行，使用空的实验目录。本配置的 UBoE 端点生成器读取该机器自己的 `/etc/hccn.conf` 和 `/etc/hccl_rootinfo.json`。先将下面三个环境变量替换为容器可见的权重目录、实际通信网卡及其 IPv4 地址。脚本沿用实测容器的 Python 3.12.13 SDK 路径，其他安装布局需对应调整 start-meta.sh 和两个角色脚本中的库路径。

```bash
export MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017
export NIC_NAME=your_nic
export NODE_IP=your_node_ip

set -e
work=/workspace/dsv41-kv-stages
test -f "$MODEL_DIR/tokenizer.json"
mkdir "$work"
cp -a . "$work/"
cd "$work"
ln -s "$MODEL_DIR" model
mkdir rpc-decode
python3 make-pd-endpoints.py
```

以下命令将容器内已有的编译产物复制到实验目录，再覆盖此次修改的 Python 文件。基础安装应对应上面的 vllm-ascend 基线。代理使用同一提交的示例代码。两个角色和代理的启动脚本均通过 PYTHONPATH 加载这份副本。

```bash
git clone --branch kv-stage-profile https://github.com/31-ryougishiki/vllm-ascend.git ascend-src
git -C ascend-src checkout --detach a036190bb620c480d94f9664c7095c3925b855d8
installed=$(python3 -c 'import importlib.util; print(next(iter(importlib.util.find_spec("vllm_ascend").submodule_search_locations)))')
mkdir -p profile-v4/examples
cp -aL "$installed" profile-v4/vllm_ascend
git -C ascend-src diff --name-only ca2ba690 HEAD -- vllm_ascend/ | while IFS= read -r file; do
    install -D -m 0644 "ascend-src/$file" "profile-v4/$file"
done
cp -a ascend-src/examples/disaggregated_prefill_v1 profile-v4/examples/
PYTHONPATH="$PWD/profile-v4" python3 -c 'from vllm_ascend.distributed.kv_transfer import stage_timing; print(stage_timing.__file__)'
```

## 启动池、P、D 和代理

从 `/workspace/dsv41-kv-stages` 执行。保持日志在 highload 目录，压测脚本会读取三份日志中的本轮事件。Memcache 使用 device_uboe，配置贡献 1 GB DRAM、0 GB HBM。各服务 HTTP 端口监听容器回环地址。

```bash
setsid bash start-meta.sh >meta.log 2>&1 </dev/null & echo $! >meta.pid
curl --noproxy '*' -fsS --retry 60 --retry-connrefused --retry-delay 2 http://127.0.0.1:29553/metrics -o /dev/null
setsid bash highload/prefill.sh 0,1,2,3 29610 1 0 "$NODE_IP" 29613 4 >highload/prefill.log 2>&1 </dev/null & echo $! >prefill.pid
setsid bash highload/decode.sh 4,5,6,7 29620 1 0 "$NODE_IP" 29623 4 >highload/decode.log 2>&1 </dev/null & echo $! >decode.pid
for port in 29610 29620; do
    curl --noproxy '*' -fsS --retry 300 --retry-all-errors --retry-delay 2 "http://127.0.0.1:$port/health" -o /dev/null
done
setsid bash highload/start-proxy.sh >highload/proxy.log 2>&1 </dev/null & echo $! >proxy.pid
curl --noproxy '*' -fsS --retry 60 --retry-all-errors --retry-delay 2 http://127.0.0.1:29630/healthcheck -o /dev/null
```

## 压测与单请求追踪

每轮用新目录名保存输入、响应和计数器快照。可从 16 并发开始。前两组给每路独立的 cache_salt，先冷请求，再回放相同输入做热请求。最后一组先预热 32,256 个共享 token，再同时送入 64 个 32,642-token 请求，其中一个使用带 dsvtrace- 前缀的 X-Request-Id 和流式响应。

```bash
cd /workspace/dsv41-kv-stages/highload
python3 -u sample_running.py >engine-samples.jsonl &
python3 -u load_test.py 8194 16 --long-answer --label n8194-c16
python3 -u load_test.py 16386 32 --long-answer --label n16386-c32
python3 make_shared_inputs.py
python3 -u trace_request.py shared-inputs.json --shared-pool --prefix 32256 --label trace64
touch monitor.stop
```

独立前缀实验检查逐请求命中长度、四个 D rank 的成功状态与字节数、预期回答和冷热轮 token ID 一致性。结果在每轮的 summary.json。共享前缀实验另检查 64 个回答、目标请求与其余请求重叠、目标各阶段事件及流式 token 计数。验收错误会导致非零退出。实测共享轮 64/64 个回答符合预期、256/256 次 PD 拉取成功，目标首 token 3.790 s、端到端 9.956 s。前述精度检查覆盖本组复述提示，开放式续写仍观察到波动。

打开 `trace64/timeline.json` 即可在 Perfetto 查看；`trace64/events.jsonl` 为对应单请求的事件，`trace64/result.json` 含请求 ID、回答与验收结果。以下命令可从服务原始日志重新导出。对业务请求，给目标请求设置唯一的 `X-Request-Id: dsvtrace-<uuid>`，再把对应 ID 传给导出器；仅有服务端日志时可省略 `--client`。

```bash
rid=$(python3 -c 'import json; print(json.load(open("trace64/result.json"))["request_id"])')
python3 export_kv_request_trace.py "$rid" --prefill prefill.log --decode decode.log \
    --proxy proxy.log --client trace64/events.jsonl --out request-trace.json
```

GET/PUT 和 PD 拉取记录同步接口的主机可见耗时；pool.npu_ready_wait 记录已有 NPU event 的剩余等待。worker 记录共享批次的主机执行区间，设备内核的运行时间需要设备侧 profiler。多个 rank 可并行，统计关键路径时按时间戳查看重叠区间。

实验结束后，在实验根目录停止本次启动的服务。

```bash
cd /workspace/dsv41-kv-stages
python3 stop.py proxy prefill decode meta
```
