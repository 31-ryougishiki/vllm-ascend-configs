export VLLM_KV_CACHE_LAYOUT=HND
export VLLM_PP_LAYER_PARTITION=41,37
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export PATH=/usr/local/python3.12.16/bin:$PATH
export PYTHONPATH=/vllm-workspace/vllm:/vllm-workspace/vllm-ascend:${PYTHONPATH:-}
export LD_LIBRARY_PATH=/usr/local/python3.12.16/lib:/usr/local/lib:${LD_LIBRARY_PATH:-}

# 超时设置
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=1800
export HCCL_CONNECT_TIMEOUT=1800
export ASCEND_TRANSFER_TIMEOUT=10000
export MC_TRANSFER_TIMEOUT=120
export VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=1800

export VLLM_HOST_IP="$local_ip"
export HCCL_IF_IP="$local_ip"
export GLOO_SOCKET_IFNAME="$nic_name"
export TP_SOCKET_IFNAME="$nic_name"
export HCCL_SOCKET_IFNAME="$nic_name"

# Ascend 运行参数
export HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTHONHASHSEED=0
export ACL_OP_INIT_MODE=1
export HCCL_BUFFSIZE=512
export VLLM_USE_FASTOKENS=1

# 模型服务：并行策略、调度、EPLB、MTP 与逐层 KV 卸载
# 每个 PP 节点使用平台传入的 NPU 列表
export ASCEND_RT_VISIBLE_DEVICES=${1:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}

# standalone 池由极光管理，平台通过 MMC_LOCAL_CONFIG_PATH 指向 mmc-local.conf
export LD_LIBRARY_PATH=/usr/local/python3.12.16/lib/python3.12/site-packages/memfabric_hybrid/lib:$LD_LIBRARY_PATH

vllm serve /mnt/share/a00821493/GLM-5.3-0day-W8A8C8-A3 \
  --data-parallel-size 1 \
  --host 0.0.0.0 \
  --port $2 \
  --tensor-parallel-size 1 \
  --prefill-context-parallel-size 16 \
  --decode-context-parallel-size 1 \
  --enable-expert-parallel \
  --pipeline-parallel-size 2 \
  --distributed-executor-backend mp \
  --master-addr $5 \
  --master-port $6 \
  --nnodes 2 \
  --node-rank $4 \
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
  --cp-kv-cache-interleave-size 128 \
  --kv-cache-dtype int8 \
  --attention_config.indexer_kv_dtype int8 \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.92 \
  --api-server-count 8 \
  --enable-eplb \
  --eplb-config '{
  "num_redundant_experts": 16,
  "window_size": 200,
  "step_interval": 200,
  "use_async": true,
  "policy": "stair"
}' \
  --additional-config '{
    "enable_fused_mc2": 3,
    "enable_flashcomm1": true,
    "enable_shared_expert_dp": true
  }' \
  --speculative-config '{
    "num_speculative_tokens": 1,
    "method": "mtp",
    "enforce_eager": true
  }' \
  --kv-transfer-config '{
  "kv_connector": "MultiConnector",
  "kv_role": "kv_producer",
  "engine_id": "0",
  "kv_port": "30000",
  "kv_load_failure_policy": "fail",
  "kv_connector_extra_config": {
    "connectors": [
      {
        "kv_connector": "MooncakeConnectorV2",
        "kv_role": "kv_producer",
        "kv_port": "30000",
        "kv_connector_extra_config": {
          "transfer_backend": "memfabric",
          "memfabric_transfer_protocol": "device_rdma",
          "use_layerwise": true,
          "prefill": {"dp_size": 1, "pp_size": 2, "pp_layer_partition": "41,37", "pcp_size": 16, "dcp_size": 1, "tp_size": 1},
          "decode": {"dp_size": 16, "pp_size": 1, "pcp_size": 1, "dcp_size": 1, "tp_size": 2}
        }
      },
      {
        "kv_connector": "AscendStoreConnector",
        "kv_role": "kv_producer",
        "kv_connector_extra_config": {
          "backend": "memcache",
          "lookup_rpc_port": "1550",
          "use_layerwise": true,
          "layerwise_num_shared_buffers": 4,
          "layerwise_prefetch_layers": 3,
          "layerwise_independent_layers": [0]
        }
      }
    ]
  }
}'
