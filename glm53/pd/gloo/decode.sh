#!/usr/bin/env bash
if [[ $# != 7 ]]; then
    echo "用法：bash $0 <NPU 列表> <API 端口> <DP size> <DP rank> <DP 主节点通信 IPv4> <DP RPC 端口> <TP size>" >&2
    exit 2
fi
route_target=$5
source "$(dirname "${BASH_SOURCE[0]}")/../common_env.sh"
export HCCL_BUFFSIZE=900
export VLLM_ASCEND_DP_ALLREDUCE_ON_NPU=1
export ASCEND_RT_VISIBLE_DEVICES="$1"

exec vllm serve /mnt/share/w00936111/weights/GLM-5.3-0day-W8A8-MXFP8-A5 \
    --host 0.0.0.0 \
    --port "$2" \
    --data-parallel-size "$3" \
    --data-parallel-rank "$4" \
    --data-parallel-address "$5" \
    --data-parallel-rpc-port "$6" \
    --tensor-parallel-size "$7" \
    --max_model_len 135000 \
    --max-num-batched-tokens 60 \
    --served-model-name glm \
    --gpu-memory-utilization 0.95 \
    --enable-expert-parallel \
    --enable-eplb \
    --eplb-config.communicator torch_gloo \
    --eplb-config.window_size 300 \
    --eplb-config.step_interval 500 \
    --eplb-config.num_redundant_experts 16 \
    --max-num-seqs 10 \
    --trust-remote-code \
    --quantization ascend \
    --enable-auto-tool-choice \
    --tool-call-parser glm47 \
    --reasoning-parser glm45 \
    --async-scheduling \
    --enable-prefix-caching \
    --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
    --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp", "enforce_eager": true}' \
    --profiler-config '{"profiler": "torch", "torch_profiler_dir": "/home/d00843668/profiling_no_pooling", "torch_profiler_with_stack": false}' \
    --kv-transfer-config '{
  "kv_connector": "MultiConnector",
  "kv_role": "kv_consumer",
  "engine_id": "3",
  "kv_connector_extra_config": {
    "connectors": [
      {
        "kv_connector": "MooncakeConnectorV2",
        "kv_role": "kv_consumer",
        "kv_port": "30300",
        "kv_connector_extra_config": {
          "use_ascend_direct": true,
          "prefill": {
            "dp_size": 1,
            "tp_size": 1,
            "pp_size": 2,
            "pp_layer_partition": "42,36",
            "pcp_size": 8
          },
          "decode": {
            "dp_size": 16,
            "tp_size": 1
          }
        }
      },
      {
        "kv_connector": "PreemptOffloadConnector",
        "kv_role": "kv_consumer",
        "kv_connector_extra_config": {
          "cpu_bytes_to_use": 4294967296
        }
      }
    ]
  }
}' \
    --kv-cache-dtype fp8 \
    --attention_config.indexer_kv_dtype fp8 \
    --additional_config '{
  "enable_cpu_binding": "True",
  "ascend_compilation_config": {
    "enable_npugraph_ex": true,
    "enable_static_kernel": false,
    "enable_super_kernel": false
  },
  "recompute_scheduler_enable": "True",
  "multistream_overlap_shared_expert": "True",
  "finegrained_tp_config": {
    "lmhead_tensor_parallel_size": 8,
    "oproj_tensor_parallel_size": 8
  },
  "enable_mlapo": true
}'
