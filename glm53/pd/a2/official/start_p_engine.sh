#!/usr/bin/env bash
set -eo pipefail

NODE_RANK=${1:?need node_rank}
PORT=${2:-8077}
LOCAL_IP=${3:?need local_ip}
VISIBLE_DEVICES=${4:-0,1,2,3,4,5,6,7}
P_MASTER_IP="<PREFILL_NODE0_IP>"
NIC_NAME="<NETWORK_INTERFACE>"
MODEL_PATH="<YOUR_MODEL_PATH>"

case "$NODE_RANK" in
  0) SERVER_ROLE_ARGS=(--api-server-count 1);;
  1|2|3) SERVER_ROLE_ARGS=(--headless);;
  *) echo "node_rank must be 0-3" >&2; exit 1;;
esac

unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY ALL_PROXY all_proxy
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh

# Cross-node PP4 uses the NPU RoCE interfaces for device communication.
# Leave HCCL_IF_IP unset and pin the host-side sockets to the business NIC.
unset HCCL_IF_IP
export HCCL_SOCKET_IFNAME="$NIC_NAME"
export VLLM_HOST_IP="$LOCAL_IP"
export GLOO_SOCKET_IFNAME="$NIC_NAME"
export TP_SOCKET_IFNAME="$NIC_NAME"
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=7200
export VLLM_RPC_TIMEOUT=360000
export VLLM_ENGINE_READY_TIMEOUT_S=1200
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
export VLLM_USE_FASTOKENS=1
export VLLM_PP_LAYER_PARTITION="20,20,20,18"

exec vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --pipeline-parallel-size 4 \
  --tensor-parallel-size 1 \
  --prefill-context-parallel-size 8 \
  --distributed-executor-backend mp \
  --nnodes 4 \
  --node-rank "$NODE_RANK" \
  --master-addr "$P_MASTER_IP" \
  --master-port 29501 \
  --data-parallel-address "$P_MASTER_IP" \
  --data-parallel-rpc-port 12980 \
  --enable-expert-parallel \
  --quantization ascend \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --seed 1024 \
  --served-model-name glm \
  --max-model-len 200000 \
  --max-num-batched-tokens 8192 \
  --max-num-seqs 64 \
  --gpu-memory-utilization 0.92 \
  --trust-remote-code \
  --async-scheduling \
  --enforce-eager \
  --safetensors-load-strategy prefetch \
  --kv-cache-dtype int8 \
  --attention_config.indexer_kv_dtype int8 \
  --enable-auto-tool-choice \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --speculative-config '{"num_speculative_tokens":1,"method":"deepseek_mtp","enforce_eager":true}' \
  --additional-config '{"enable_flashcomm1":true,"enable_shared_expert_dp":true,"ascend_compilation_config":{"fuse_muls_add":true}}' \
  --kv-transfer-config '{
    "kv_connector": "MooncakeConnectorV2",
    "kv_role": "kv_producer",
    "engine_id": "0",
    "kv_port": "30000",
    "kv_connector_extra_config": {
      "use_ascend_direct": true,
      "prefill": {"dp_size": 1, "pp_size": 4, "tp_size": 1, "pcp_size": 8, "pp_layer_partition": "20,20,20,18"},
      "decode": {"dp_size": 16, "tp_size": 2}
    }
  }' \
  "${SERVER_ROLE_ARGS[@]}"
