#!/usr/bin/env bash
P0_IP="<PREFILL_NODE0_IP>"
D0_IP="<DECODE_NODE0_IP>"
D1_IP="<DECODE_NODE1_IP>"
D2_IP="<DECODE_NODE2_IP>"
D3_IP="<DECODE_NODE3_IP>"

unset ftp_proxy FTP_PROXY http_proxy HTTP_PROXY https_proxy HTTPS_PROXY ALL_PROXY all_proxy

python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
  --host 0.0.0.0 --port 8000 --workers 8 \
  --prefiller-hosts "$P0_IP" --prefiller-ports 8077 \
  --decoder-hosts "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
    "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" \
    "$D2_IP" "$D2_IP" "$D2_IP" "$D2_IP" \
    "$D3_IP" "$D3_IP" "$D3_IP" "$D3_IP" \
  --decoder-ports 10010 10011 10012 10013 10010 10011 10012 10013 \
    10010 10011 10012 10013 10010 10011 10012 10013
