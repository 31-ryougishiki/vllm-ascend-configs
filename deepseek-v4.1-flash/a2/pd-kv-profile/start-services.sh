#!/usr/bin/env bash
# Source this file in the prepared experiment shell to keep its job PIDs and metrics URL.
cd "$RUN"
export MEMCACHE_CONFIG_DIR="$RUN/memcache"
mkdir -p "$MEMCACHE_CONFIG_DIR"
export MMC_META_CONFIG_PATH="$MEMCACHE_CONFIG_DIR/meta.conf"
export MMC_LOCAL_CONFIG_PATH="$MEMCACHE_CONFIG_DIR/mmc-local-standalone.conf"
export MEMCACHE_METRICS_URL="http://$NODE_IP:7000/metrics"
sed "s/<META_SERVICE_IP>/$NODE_IP/g" "$A2_RECIPE/memcache/meta.conf.in" >"$MMC_META_CONFIG_PATH"
sed "s/<META_SERVICE_IP>/$NODE_IP/g" "$A2_RECIPE/memcache/mmc-local-standalone.conf.in" >"$MMC_LOCAL_CONFIG_PATH"
# 成功环境为 /usr/local/python3.12.16/lib/python3.12/site-packages；按本容器实际安装位置取值，可预设覆盖。
export MEMCACHE_INSTALL_PATH="${MEMCACHE_INSTALL_PATH:-$(python3 -c 'import importlib.util,pathlib; print(pathlib.Path(importlib.util.find_spec("memcache_hybrid").origin).parent.parent)')}"
export LD_LIBRARY_PATH="$MEMCACHE_INSTALL_PATH/memcache_hybrid/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}:/usr/local/lib/"
export PYTHONHASHSEED=0 VLLM_USE_V2_MODEL_RUNNER=1
python3 -c 'import acl, acl.rt; from memcache_hybrid import MetaService'
case_pids="$RUN/services.pids"
export VLLM_ASCEND_KV_STAGE_TIMING=1 VLLM_ASCEND_KV_TRACE_PREFIX=dsvtrace-
export VLLM_LOGGING_CONFIG_PATH="$RECIPE/logging.json"
export VLLM_HOST_IP="$NODE_IP" HCCL_IF_IP="$NODE_IP" GLOO_SOCKET_IFNAME="$NIC_NAME"
export HCCL_SOCKET_IFNAME="$NIC_NAME" TP_SOCKET_IFNAME="$NIC_NAME"
# device_rdma uses the configured NPU RoCE network.
export HCCL_INTRA_ROCE_ENABLE=1 HCCL_INTRA_PCIE_ENABLE=0
export HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=1024 HCCL_CONNECT_TIMEOUT=1200 HCCL_EXEC_TIMEOUT=3600
export VLLM_ENGINE_READY_TIMEOUT_S=36000 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export no_proxy="127.0.0.1,localhost,$NODE_IP"
python3 - <<'PY'
import json, os
from pathlib import Path
for role in ("P", "D"):
    side = "kv_producer" if role == "P" else "kv_consumer"
    port = 26010 if role == "P" else 27010
    topology = {"prefill":{"dp_size":1,"tp_size":4},"decode":{"dp_size":1,"tp_size":4}}
    pd = dict(kv_connector="MooncakeHybridConnector", kv_role=side, kv_port=port,
              kv_connector_extra_config=topology)
    store = dict(kv_connector="AscendStoreConnector", kv_role=side, kv_connector_extra_config={
        "backend":"memcache","use_layerwise":False,"lookup_rpc_port":"0"})
    Path(f"kv-{role}.json").write_text(json.dumps(dict(kv_connector="MultiConnector",kv_role=side,
        engine_id=role,kv_port=port,kv_load_failure_policy="fail",kv_connector_extra_config={"connectors":[pd,store]})))
PY
python3 -c 'from memcache_hybrid import MetaService; MetaService.main()' >meta.log 2>&1 & meta=$!
printf '%s %s\\n' meta "$meta" >>"$case_pids"
for ((i=0; i<60; i++)); do
    kill -0 "$meta" || { cat meta.log; exit 1; }
    if curl --noproxy '*' -fsS --max-time 2 "$MEMCACHE_METRICS_URL" -o meta-start.prom 2>/dev/null; then break; fi
    sleep 1
done
curl --noproxy '*' -fsS --max-time 2 "$MEMCACHE_METRICS_URL" -o meta-start.prom
serve_role() {
    local role=$1 cards=$2 api=$3 rpc=$4 host_range=$5 npu_range=$6
    shift 6
    export ASCEND_RT_VISIBLE_DEVICES="$cards"
    export HCCL_HOST_SOCKET_PORT_RANGE="$host_range" HCCL_NPU_SOCKET_PORT_RANGE="$npu_range"
    export VLLM_RPC_BASE_PATH="$RUN/rpc-$role"
    mkdir -p "$VLLM_RPC_BASE_PATH"
    exec vllm serve "$VIEW" --host 127.0.0.1 --port "$api" --served-model-name dsv41 \
      --data-parallel-size 1 --data-parallel-address "$NODE_IP" --data-parallel-rpc-port "$rpc" \
      --tensor-parallel-size 4 --enable-expert-parallel --language-model-only \
      --quantization ascend --trust-remote-code --seed 1024 \
      --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' --safetensors-load-strategy lazy \
      --max-model-len "${MAX_LEN:-4096}" --max-num-seqs "${MAX_SEQS:-4}" --block-size 128 \
      --enforce-eager --no-async-scheduling --disable-prefix-caching --gpu-memory-utilization 0.90 \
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
