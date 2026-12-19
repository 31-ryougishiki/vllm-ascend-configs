export VLLM_KV_CACHE_LAYOUT=BLHNC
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
export HCCL_BUFFSIZE=1024
export ASCEND_RT_VISIBLE_DEVICES="$1"

# 模型服务：并行策略、调度、MTP、HiSparse 与逐层 PD 传输
# HiSparse 使用本机 Host 内存，保留 MemFabric 依赖库路径
export LD_LIBRARY_PATH=/usr/local/python3.12.16/lib/python3.12/site-packages/memfabric_hybrid/lib:$LD_LIBRARY_PATH

vllm serve /mnt/share/a00821493/GLM-5.3-0day-W8A8C8-A3 \
  --tensor-parallel-size 2 \
  --data-parallel-size 16 \
  --distributed-executor-backend mp \
  --host 0.0.0.0 \
  --port $2 \
  --data-parallel-rank $4 \
  --data-parallel-address $5 \
  --data-parallel-rpc-port $6 \
  --decode-context-parallel-size 1 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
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
  --cp-kv-cache-interleave-size 128 \
  --kv-cache-dtype int8 \
  --attention-config '{
    "indexer_kv_dtype": "int8",
    "hisparse_config": {
      "eager_host_mirror": true
    }
  }' \
  --max-num-batched-tokens 288 \
  --gpu-memory-utilization 0.92 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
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
  "engine_id": "1",
  "kv_port": "30200",
  "kv_load_failure_policy": "fail",
  "kv_connector_extra_config": {
    "connectors": [
      {
        "kv_connector": "HiSparseConnector",
        "kv_role": "kv_consumer",
        "kv_connector_extra_config": {
          "host_pool_gib": 60,
          "transfer_backend": "memfabric"
        }
      },
      {
        "kv_connector": "MooncakeConnectorV2",
        "kv_role": "kv_consumer",
        "kv_port": "30200",
        "kv_connector_extra_config": {
          "transfer_backend": "memfabric",
          "memfabric_transfer_protocol": "device_rdma",
          "use_layerwise": true,
          "prefill": {"dp_size": 1, "pp_size": 2, "pp_layer_partition": "41,37", "pcp_size": 16, "dcp_size": 1, "tp_size": 1},
          "decode": {"dp_size": 16, "pp_size": 1, "pcp_size": 1, "dcp_size": 1, "tp_size": 2}
        }
      }
    ]
  }
}'
