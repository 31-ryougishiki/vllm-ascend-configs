#!/bin/bash
cd /workspace/dsv41-kv-stages
export VLLM_ASCEND_KV_TRACE_PREFIX=dsvtrace- VLLM_ASCEND_KV_STAGE_TIMING=1
export PYTHONPATH="$PWD/profile-v4:${PYTHONPATH:-}"
exec python3 -u profile-v4/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py --trace-kv-requests --host 127.0.0.1 --port 29630 --prefiller-hosts 127.0.0.1 --prefiller-ports 29610 --decoder-hosts 127.0.0.1 --decoder-ports 29620
