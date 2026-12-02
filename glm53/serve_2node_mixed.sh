#!/usr/bin/env bash

nic_name=自动获取
local_ip=自动获取

unset HCCL_INTRA_ROCE_ENABLE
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
export VLLM_PP_LAYER_PARTITION="42,36"
export VLLM_USE_FASTOKENS=1
export VLLM_DISABLE_COMPILE_CACHE=1
export VLLM_USE_V2_MODEL_RUNNER=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'

vllm serve /mnt/share/w00936111/weights/GLM-5.3-0day-W8A8C8-MXFP8-A5 \
    --host 0.0.0.0 \
    --port 8000 \
    --prefill-context-parallel-size 8 \
    --tensor-parallel-size 1 \
    --enable-expert-parallel \
    --pipeline-parallel-size 2 \
    --distributed-executor-backend mp \
    --master-addr "$local_ip" \
    --master-port 7060 \
    --nnodes 2 \
    --node-rank 0 \
    --max_model_len 135000 \
    --max-num-batched-tokens 16384 \
    --served-model-name glm \
    --gpu-memory-utilization 0.9 \
    --max-num-seqs 500 \
    --trust-remote-code \
    --enforce-eager \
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
