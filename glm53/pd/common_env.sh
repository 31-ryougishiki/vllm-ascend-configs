#!/usr/bin/env bash
# 由角色启动脚本加载。发生错误时，调用脚本随之退出。
unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY
source /root/.bashrc
set -eo pipefail
unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY
unset HCCL_INTRA_ROCE_ENABLE

# Prefill 查询到另一台 Prefill 的路由，Decode 查询到 DP 主节点的路由。
route=$(ip -4 -o route get "$route_target")
nic_name=$(awk '{for (i=1; i<NF; i++) if ($i=="dev") {print $(i+1); exit}}' <<< "$route")
local_ip=$(awk '{for (i=1; i<NF; i++) if ($i=="src") {print $(i+1); exit}}' <<< "$route")
if [[ $nic_name == lo && -n $local_ip ]]; then
    # DP 主节点上，到自身地址的路由指向 lo。按通信 IP 找回所属网卡。
    nic_name=$(ip -4 -o addr show | awk -v ip="$local_ip" '{split($4,a,"/"); if (a[1]==ip) {split($2,n,"@"); print n[1]; exit}}')
fi
if [[ -z $nic_name || -z $local_ip || $nic_name == lo ]]; then
    echo "无法确定到 $route_target 的通信网卡和本机 IPv4：$route" >&2
    exit 1
fi
export HCCL_IF_IP="$local_ip"
export GLOO_SOCKET_IFNAME="$nic_name"
export TP_SOCKET_IFNAME="$nic_name"
export HCCL_SOCKET_IFNAME="$nic_name"

export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
mkdir -p "$PROMETHEUS_MULTIPROC_DIR"
export HCCL_DFS_CONFIG="task_exception:off,inconsistent_check:off"
export HCCL_ALGO=level0:fullmesh
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=1800
export HCCL_CONNECT_TIMEOUT=1800
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export ASCEND_PROCESS_LOG_PATH="$PWD/$(date +%Y%m%d_%H%M%S)/plog"
mkdir -p "$ASCEND_PROCESS_LOG_PATH"
export VLLM_USE_FASTOKENS=1
export VLLM_DISABLE_COMPILE_CACHE=1
export VLLM_USE_V2_MODEL_RUNNER=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
