#!/usr/bin/env bash
set -eo pipefail

PORT=${2:-8077}
LOCAL_IP=${1:?need local_ip}
VISIBLE_DEVICES=0,1,2,3,4,5,6,7
NIC_NAME=${3:?need network_interface}
MODEL_PATH=${4:?need reduced_checkpoint_path}

unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY ALL_PROXY all_proxy
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh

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
unset VLLM_PP_LAYER_PARTITION

exec vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --pipeline-parallel-size 1 \
  --tensor-parallel-size 1 \
  --prefill-context-parallel-size 8 \
  --distributed-executor-backend mp \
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
  --additional-config '{"enable_flashcomm1":true,"enable_shared_expert_dp":true,"ascend_compilation_config":{"fuse_muls_add":true}}' \
  --kv-transfer-config '{
    "kv_connector": "MooncakeConnectorV2",
    "kv_role": "kv_producer",
    "engine_id": "0",
    "kv_port": "30000",
    "kv_connector_extra_config": {
      "use_ascend_direct": true,
      "prefill": {"dp_size": 1, "pp_size": 1, "tp_size": 1, "pcp_size": 8},
      "decode": {"dp_size": 16, "tp_size": 2}
    }
  }' \
  --api-server-count 1
