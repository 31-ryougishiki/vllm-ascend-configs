# GLM-5.3 PD 分离部署

同一角色的所有 rank 运行同一版本的脚本。两种版本通过 `--eplb-config.communicator` 显式指定专家权重迁移后端。HIXL 要求所有 EPLB rank 均具备可用且一致的 HIXL 绑定、CANN HIXL 运行时和设备间连通性。[vLLM Ascend 官方 EPLB 文档](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/expert_parallelism_load_balancer.html#eplb-communicator-selection)

| EPLB 通信器 | Prefill | Decode |
| --- | --- | --- |
| `torch_gloo` | [gloo/prefill.sh](gloo/prefill.sh) | [gloo/decode.sh](gloo/decode.sh) |
| `hixl` | [hixl/prefill.sh](hixl/prefill.sh) | [hixl/decode.sh](hixl/decode.sh) |

从仓库根目录运行。以下以 Gloo 为例，使用 HIXL 时将命令路径中的 `gloo` 换为 `hixl`。将尖括号占位符替换为实际部署值。

```bash
# Prefill 节点 0，提供 API
bash glm53/pd/gloo/prefill.sh 0 8000 <Prefill节点1通信IPv4>

# Prefill 节点 1，以 headless 模式加入节点 0
bash glm53/pd/gloo/prefill.sh 1 8000 <Prefill节点0通信IPv4>

# Decode 每个 DP rank 执行一次。全组共 16 个 rank，TP=1。
bash glm53/pd/gloo/decode.sh <本rank的NPU编号> <本rank的API端口> 16 <全局DP-rank> <DP主节点通信IPv4> <全组共用的DP-RPC端口> 1
```

Prefill 使用 MooncakeConnectorV2 生产 KV。Decode 使用 MultiConnector 组合 MooncakeConnectorV2 与 PreemptOffloadConnector，后者的 CPU 空间为 4 GiB。同机 Decode 进程分别指定 NPU 和 API 端口。网卡与本机 IPv4 均由脚本按通信地址自动获取。
