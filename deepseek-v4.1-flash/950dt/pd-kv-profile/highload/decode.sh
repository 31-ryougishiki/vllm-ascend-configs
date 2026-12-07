#!/usr/bin/env bash
# Arguments: visible NPU IDs, API port, DP size, DP rank, local/coordinator IP, RPC port, TP size.
nic_name="$NIC_NAME"
local_ip="$5"
MODEL_PATH="/workspace/dsv41-kv-stages/model"
export VLLM_RPC_BASE_PATH=/workspace/dsv41-kv-stages/rpc-decode
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_HOST_IP="$local_ip"
export HCCL_IF_IP="$local_ip"
export GLOO_SOCKET_IFNAME="$nic_name"
export TP_SOCKET_IFNAME="$nic_name"
export HCCL_SOCKET_IFNAME="$nic_name"
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export HCCL_HOST_SOCKET_PORT_RANGE=58700-58763
export HCCL_NPU_SOCKET_PORT_RANGE=58800-58863
export HCCL_BUFFSIZE=256
export HCCL_CONNECT_TIMEOUT=120
export HCCL_EXEC_TIMEOUT=3600
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_RT_VISIBLE_DEVICES="$1"
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
MEMCACHE_INSTALL_PATH="/usr/local/python3.12.13/lib/python3.12/site-packages"
MEMCACHE_CONFIG_DIR="/workspace/dsv41-kv-stages"
export MMC_LOCAL_CONFIG_PATH="$MEMCACHE_CONFIG_DIR/mmc-uboe.conf"
export LD_LIBRARY_PATH="$MEMCACHE_INSTALL_PATH/memcache_hybrid/lib:$MEMCACHE_INSTALL_PATH/memfabric_hybrid/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH=/workspace/dsv41-kv-stages/profile-v4:${PYTHONPATH:-}
export VLLM_ASCEND_KV_TRACE_PREFIX=dsvtrace-
export VLLM_ASCEND_KV_STAGE_TIMING=1
export VLLM_LOGGING_CONFIG_PATH=/workspace/dsv41-kv-stages/logging.json
exec vllm serve "$MODEL_PATH" --language-model-only --api-server-count 1 --kv-cache-memory-bytes 6442450944 \
    --host 127.0.0.1 \
    --port "$2" \
    --served-model-name dsv41 \
    --data-parallel-size "$3" \
    --data-parallel-size-local 1 \
    --data-parallel-address "$5" \
    --data-parallel-rpc-port "$6" \
    --tensor-parallel-size "$7" \
    --enable-expert-parallel \
    --max-model-len 32768 \
    --max-num-batched-tokens 1024 \
    --max-num-seqs 32 --no-async-scheduling \
    --gpu-memory-utilization 0.92 \
    --block-size 128 \
    --quantization deepseek_v4_fp8 \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
    --tokenizer-mode deepseek_v41 \
    --tool-call-parser deepseek_v41 \
    --reasoning-parser deepseek_v41 \
    --enable-auto-tool-choice \
    --trust-remote-code \
    --enable-prefix-caching \
    --no-swa-bounded-replay \
    --enforce-eager \
    --additional-config '{
        "multistream_overlap_shared_expert": false,
        "combine_quant_mode": 4,
        "scheduler_config": {
            "recompute_scheduler_enable": true
        }
    }' \
    --kv-transfer-config '{
        "kv_connector": "MultiConnector",
        "kv_role": "kv_consumer",
        "kv_load_failure_policy": "fail",
        "kv_connector_extra_config": {
            "ascend_local_comm_res_path": "/workspace/dsv41-kv-stages/pd-endpoints",
            "connectors": [
                {
                    "kv_connector": "MooncakeHybridConnector",
                    "kv_role": "kv_consumer",
                    "kv_port": 27010,
                    "kv_connector_extra_config": {
                        "prefill": {
                            "dp_size": 1,
                            "tp_size": 4
                        },
                        "decode": {
                            "dp_size": 1,
                            "tp_size": 4
                        }
                    }
                },
                {
                    "kv_connector": "AscendStoreConnector",
                    "kv_role": "kv_consumer",
                    "kv_connector_extra_config": {
                        "backend": "memcache",
                        "lookup_rpc_port": "0",
                        "use_layerwise": false
                    }
                }
            ]
        }
    }'
