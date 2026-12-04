#!/usr/bin/env bash
set -eo pipefail

VISIBLE_DEVICES=${1:?need visible_devices}
PORT=${2:?need port}
DP_SIZE=${3:?need dp_size}
DP_RANK=${4:?need dp_rank}
DP_ADDRESS=${5:?need dp_address}
DP_RPC_PORT=${6:?need dp_rpc_port}
TP_SIZE=${7:?need tp_size}
LOCAL_IP="<CURRENT_DECODE_NODE_IP>"
NIC_NAME="<NETWORK_INTERFACE>"
MODEL_PATH="<YOUR_MODEL_PATH>"

unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY ALL_PROXY all_proxy
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh

export VLLM_HOST_IP="$LOCAL_IP"
export HCCL_IF_IP="$LOCAL_IP"
export GLOO_SOCKET_IFNAME="$NIC_NAME"
export TP_SOCKET_IFNAME="$NIC_NAME"
export HCCL_SOCKET_IFNAME="$NIC_NAME"
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=7200
export VLLM_RPC_TIMEOUT=360000
export VLLM_ENGINE_READY_TIMEOUT_S=1200
export VLLM_ASCEND_ENABLE_MLAPO=1
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export VLLM_USE_V2_MODEL_RUNNER=1
export CPU_AFFINITY_CONF=1
export ACL_OP_INIT_MODE=1
export ASCEND_RT_VISIBLE_DEVICES="$VISIBLE_DEVICES"

exec vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --data-parallel-size "$DP_SIZE" \
  --data-parallel-rank "$DP_RANK" \
  --data-parallel-address "$DP_ADDRESS" \
  --data-parallel-rpc-port "$DP_RPC_PORT" \
  --tensor-parallel-size "$TP_SIZE" \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --seed 1024 \
  --served-model-name glm \
  --max-model-len 200000 \
  --max-num-batched-tokens 256 \
  --max-num-seqs 32 \
  --gpu-memory-utilization 0.92 \
  --trust-remote-code \
  --async-scheduling \
  --quantization ascend \
  --safetensors-load-strategy prefetch \
  --kv-cache-dtype int8 \
  --attention_config.indexer_kv_dtype int8 \
  --enable-auto-tool-choice \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --additional-config '{"recompute_scheduler_enable":true,"enable_sparse_sfa_c8":true,"enable_sparse_li_c8":true,"enable_shared_expert_dp":true}' \
  --speculative-config '{"num_speculative_tokens":3,"method":"deepseek_mtp","enforce_eager":true}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kv-transfer-config '{
    "kv_connector": "MooncakeConnectorV2",
    "kv_role": "kv_consumer",
    "engine_id": "1",
    "kv_port": "30100",
    "kv_connector_extra_config": {
      "use_ascend_direct": true,
      "prefill": {"dp_size": 1, "pp_size": 4, "tp_size": 1, "pcp_size": 8, "pp_layer_partition": "20,20,20,18"},
      "decode": {"dp_size": 16, "tp_size": 2}
    }
  }'
