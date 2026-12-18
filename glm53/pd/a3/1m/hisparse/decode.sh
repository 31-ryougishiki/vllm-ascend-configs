#!/usr/bin/env bash
set -e

local_ip="${LOCAL_IP:?请设置本机业务IP LOCAL_IP}"
nic_name="${NIC_NAME:?请设置业务网卡 NIC_NAME}"

# 平台参数：
# $1 当前实例NPU列表；$2 API端口；$3 保留
# $4 DP rank；$5 DP协调地址；$6 DP RPC端口

export VLLM_KV_CACHE_LAYOUT=BLHNC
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
export ASCEND_RT_VISIBLE_DEVICES="$1"
export LD_LIBRARY_PATH=/usr/local/python3.12.16/lib/python3.12/site-packages/memfabric_hybrid/lib:$LD_LIBRARY_PATH
# BEGIN c06677a4 candidate operators
candidate_qsfa=/tmp/c06677a4-three-pr-20261205/runtime/qsfa/vendors/custom_transformer
candidate_mla=/tmp/c06677a4-three-pr-20261205/runtime/mla/vendors/c06677a4_mla_transformer
test -s "$candidate_qsfa/op_api/lib/libcust_opapi.so" && test -s "$candidate_mla/op_api/lib/libcust_opapi.so" || exit 71
export ASCEND_CUSTOM_OPP_PATH="$candidate_qsfa:$candidate_mla:/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
# END c06677a4 candidate operators

exec vllm serve /mnt/share/weight/GLM-5.3-0day-W8A8C8-A3 \
  --decode-context-parallel-size 1 \
  --cp-kv-cache-interleave-size 128 \
  --tensor-parallel-size 8 \
  --data-parallel-size 4 \
  --host 0.0.0.0 \
  --port "$2" \
  --data-parallel-rank "$4" \
  --data-parallel-address "$5" \
  --data-parallel-rpc-port "$6" \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --no-enable-prefix-caching \
  --async-scheduling \
  --seed 1024 \
  --served-model-name glm5 \
  --max-model-len 1048576 \
  --trust-remote-code \
  --max-num-seqs 48 \
  --quantization ascend \
  --safetensors-load-strategy prefetch \
  --enable-auto-tool-choice \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --block-size 128 \
  --kv-cache-dtype int8 \
  --attention_config.indexer_kv_dtype int8 \
  --max-num-batched-tokens 288 \
  --gpu-memory-utilization 0.90 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --profiler-config '{"profiler": "torch", "torch_profiler_dir": "/home/zxy/prof_dir", "torch_profiler_with_stack": false}' \
  --additional-config '{
    "recompute_scheduler_enable": true,
    "enable_fused_mc2": 3,
    "enable_shared_expert_dp": true
  }' \
  --speculative-config '{
    "num_speculative_tokens": 5,
    "method": "mtp",
    "enforce_eager": false
  }' \
  --kv-transfer-config '{
    "kv_connector": "MultiConnector",
    "kv_role": "kv_consumer",
    "kv_connector_extra_config": {
      "connectors": [
        {
          "kv_connector": "HiSparseConnector",
          "kv_role": "kv_consumer",
          "kv_connector_extra_config": {
            "host_pool_gib": 56,
            "transfer_backend": "memfabric"
          }
        },
        {
          "kv_connector": "MooncakeConnectorV2",
          "kv_role": "kv_consumer",
          "kv_port": "30200",
          "kv_connector_extra_config": {
            "transfer_backend": "memfabric",
            "memfabric_transfer_protocol": "device_rdma"
          }
        }
      ]
    }
  }'
