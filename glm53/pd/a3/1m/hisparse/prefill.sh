#!/usr/bin/env bash
export VLLM_PP_LAYER_PARTITION="41,37"
:
set -e

# 每个节点填写自己的业务IP、网卡
local_ip="${LOCAL_IP:?请设置本机业务IP LOCAL_IP}"
nic_name="${NIC_NAME:?请设置业务网卡 NIC_NAME}"

# 平台参数：
# $1 NPU列表；$2 API端口；$3 保留
# $4 node-rank（0/1）；$5 P master地址；$6 master端口

export VLLM_KV_CACHE_LAYOUT=HND
:
export VLLM_ENGINE_READY_TIMEOUT_S=1800

export PATH=/usr/local/python3.12.16/bin:$PATH
export PYTHONPATH=/vllm-workspace/vllm:/vllm-workspace/vllm-ascend:${PYTHONPATH:-}
export LD_LIBRARY_PATH=/usr/local/python3.12.16/lib:/usr/local/lib:${LD_LIBRARY_PATH:-}

export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=1800
export HCCL_CONNECT_TIMEOUT=1800
export ASCEND_TRANSFER_TIMEOUT=10000
export MC_TRANSFER_TIMEOUT=120

export VLLM_HOST_IP="$local_ip"
export HCCL_IF_IP="$local_ip"
export GLOO_SOCKET_IFNAME="$nic_name"
export TP_SOCKET_IFNAME="$nic_name"
export HCCL_SOCKET_IFNAME="$nic_name"

export HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTHONHASHSEED=0
export ACL_OP_INIT_MODE=1
export HCCL_BUFFSIZE=1024
export VLLM_USE_FASTOKENS=1
export ASCEND_RT_VISIBLE_DEVICES="${1:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
export LD_LIBRARY_PATH=/usr/local/python3.12.16/lib/python3.12/site-packages/memfabric_hybrid/lib:$LD_LIBRARY_PATH
source /etc/profile.d/purep-r220.sh
export HCCL_NPU_SOCKET_PORT_RANGE=51000-51100
export HCCL_INTER_HCCS_DISABLE=FALSE

exec vllm serve /mnt/share/weight/GLM-5.3-0day-W8A8C8-A3 \
  --decode-context-parallel-size 16 \
  --cp-kv-cache-interleave-size 128 \
  --pipeline-parallel-size 2 \
  --data-parallel-size 1 \
  --prefill-context-parallel-size 16 \
  --tensor-parallel-size 1 \
  --host 0.0.0.0 \
  --port "$2" \
  --enable-expert-parallel \
  --distributed-executor-backend mp \
  --master-addr "$5" \
  --master-port "$6" \
  --nnodes 2 \
  --node-rank "$4" \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --async-scheduling \
  --seed 1024 \
  --served-model-name glm5 \
  --max-model-len 1048576 \
  --trust-remote-code \
  --max-num-seqs 64 \
  --quantization ascend \
  --safetensors-load-strategy prefetch \
  --enable-auto-tool-choice \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --enforce-eager \
  --block-size 128 \
  --kv-cache-dtype int8 \
  --attention_config.indexer_kv_dtype int8 \
  --profiler-config '{"profiler": "torch", "torch_profiler_dir": "/home/zxy/prof_dir", "torch_profiler_with_stack": false}' \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.88 \
  --enable-eplb \
--eplb-config '{
  "num_redundant_experts": 32,
  "window_size": 200,
  "step_interval": 200,
  "use_async": true,
  "policy": "stair"
}' \
  --additional-config '{
    "enable_fused_mc2": 3,
    "enable_flashcomm1": true,
    "enable_shared_expert_dp": true,
    "eplb_config": {
      "load_collection_phase": "prefill"
    }
  }' \
  --speculative-config '{
    "num_speculative_tokens": 1,
    "method": "mtp",
    "enforce_eager": true
  }' \
  --kv-transfer-config '{
    "kv_connector": "MooncakeConnectorV2",
    "kv_role": "kv_producer",
    "kv_port": "30000",
    "kv_connector_extra_config": {
      "transfer_backend": "memfabric",
      "memfabric_transfer_protocol": "device_rdma"
    }
  }'
