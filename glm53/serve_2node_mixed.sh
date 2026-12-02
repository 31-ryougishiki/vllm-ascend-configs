#!/usr/bin/env bash
# 两台机器分别执行：bash glm53/serve_2node_mixed.sh <本机 rank：0 或 1> <对端通信 IPv4>
if [[ $# != 2 || ! $1 =~ ^[01]$ ]]; then
    echo "用法：bash $0 <0|1> <对端通信 IPv4>" >&2
    exit 2
fi
node_rank=$1
peer_ip=$2

unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY
source /root/.bashrc
set -eo pipefail
unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY
unset HCCL_INTRA_ROCE_ENABLE

route=$(ip -4 -o route get "$peer_ip")
nic_name=$(awk '{for (i=1; i<NF; i++) if ($i=="dev") {print $(i+1); exit}}' <<< "$route")
local_ip=$(awk '{for (i=1; i<NF; i++) if ($i=="src") {print $(i+1); exit}}' <<< "$route")
if [[ -z $nic_name || -z $local_ip || $nic_name == lo ]]; then
    echo "无法从到 $peer_ip 的路由确定跨机通信网卡和本机 IPv4：$route" >&2
    exit 1
fi

master_addr=$local_ip
node_args=()
if [[ $node_rank == 1 ]]; then
    master_addr=$peer_ip
    node_args+=(--headless)
fi
echo "node_rank=$node_rank nic_name=$nic_name local_ip=$local_ip master_addr=$master_addr"

export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
mkdir -p "$PROMETHEUS_MULTIPROC_DIR"
export HCCL_DFS_CONFIG="task_exception:off,inconsistent_check:off"
export HCCL_IF_IP="$local_ip"
export GLOO_SOCKET_IFNAME="$nic_name"
export TP_SOCKET_IFNAME="$nic_name"
export HCCL_SOCKET_IFNAME="$nic_name"
export HCCL_ALGO=level0:fullmesh

export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=1800
export HCCL_CONNECT_TIMEOUT=1800
export HCCL_BUFFSIZE=2400

export VLLM_ASCEND_ENABLE_FLASHCOMM1=1
export VLLM_ASCEND_ENABLE_PREFETCH_MLP=1
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TASK_QUEUE_ENABLE=1

dir="$PWD/$(date +%Y%m%d_%H%M%S)/plog"
mkdir -p "$dir"
export ASCEND_PROCESS_LOG_PATH="$dir"

export VLLM_PP_LAYER_PARTITION="42,36"
export VLLM_USE_FASTOKENS=1
export VLLM_DISABLE_COMPILE_CACHE=1
export VLLM_USE_V2_MODEL_RUNNER=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'

exec vllm serve /mnt/share/w00936111/weights/GLM-5.3-0day-W8A8C8-MXFP8-A5 \
    --host 0.0.0.0 \
    --port 8000 \
    --prefill-context-parallel-size 8 \
    --tensor-parallel-size 1 \
    --enable-expert-parallel \
    --pipeline-parallel-size 2 \
    --distributed-executor-backend mp \
    --master-addr "$master_addr" \
    --master-port 7060 \
    --nnodes 2 \
    --node-rank "$node_rank" \
    "${node_args[@]}" \
    --max_model_len 135000 \
    --max-num-batched-tokens 8192 \
    --served-model-name glm \
    --gpu-memory-utilization 0.9 \
    --max-num-seqs 500 \
    --trust-remote-code \
    --quantization ascend \
    --enable-auto-tool-choice \
    --tool-call-parser glm47 \
    --reasoning-parser glm47 \
    --async-scheduling \
    --enable-prefix-caching \
    --speculative-config '{"num_speculative_tokens": 1,"method": "deepseek_mtp", "enforce_eager":true}' \
    --kv-cache-dtype fp8 \
    --attention_config.indexer_kv_dtype fp8 \
    --additional_config '{"enable_cpu_binding": "True", "enable_flashcomm1": true, "enable_fused_mc2": 2 ,"enable_shared_expert_dp": true}'
