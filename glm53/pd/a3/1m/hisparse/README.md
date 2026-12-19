# GLM-5.3 W8A8C8 · A3 四机 PD 分离 · 1M

本版从 [128K 带池化基线](../../128k/pooled/) 派生，沿用极光的 `local_ip`、`nic_name`、位置参数、模型路径 `/mnt/share/a00821493/GLM-5.3-0day-W8A8C8-A3` 和极光管理的 standalone 池。最大长度为输入与输出合计 1,048,576 token。

**本包链路为 A3 超节点内 HCCS。** MemCache 使用 `device_sdma`，P/D 的 Mooncake 使用 `sdma`。需要灵衢计算网络 1.5 或更高版本。若四机走 NPU RDMA，请整套使用 [RDMA 脚本与配置](rdma/)。先确认配套 SDK 支持现场链路。

| 机器 | 平台部署 | 并行和端口示例 | Host 内存预算 |
| --- | --- | --- | --- |
| P0 | P rank 0、MetaService、一个 provider | PP 第 1 段 41 层，PCP16、TP1，API 8100 | 向 MemCache 提供 64 GB |
| P1 | P rank 1、一个 provider | PP 第 2 段 37 层，PCP16、TP1 | 向 MemCache 提供 64 GB |
| D0 | DP rank 0–7 | 每副本 TP2，API 8200–8207 | TP 共享时约 480 GiB |
| D1 | DP rank 8–15 | 每副本 TP2，API 8200–8207 | TP 共享时约 480 GiB |

## 1. 极光池化配置

三份配置中的 `<P0_IP>` 均替换为 **P0 节点 IP**，选择两台 P 均能访问的池化网络地址。配置里的尖括号一起替换。按下表由极光下发，已有对应服务时复用，避免重复启动。

| 文件 | 下发对象 | 核对项 |
| --- | --- | --- |
| [mmc-meta.conf](mmc-meta.conf) | P0 上一个 MetaService，`MMC_META_CONFIG_PATH` | 39100 元数据、39101 配置、39102 指标 |
| [mmc-local-standalone.conf](mmc-local-standalone.conf) | P0、P1 各一个独立 provider，`MMC_LOCAL_CONFIG_PATH` | 各提供 64 GB DRAM，共 128 GB，HBM 为 0，SSD 关闭 |
| [mmc-local.conf](mmc-local.conf) | P0、P1 上的 vLLM worker，`MMC_LOCAL_CONFIG_PATH` | DRAM 和 HBM 贡献均为 0，SSD 关闭 |

先启动 MetaService，再确认两个 provider 各自注册的容量非零，最后拉起 P/D。两种 local 配置必须使用相同的地址、协议、`world_size` 和容量上限。`world_size=256` 是可接入的 LocalService 数量上限，当前为 32 个 P worker 加 2 个 provider。`max.dram.size=1024GB` 沿用参考值，控制每个服务的上限，实际贡献由 `dram.size` 决定。A3 的 worker 启动校验会拒绝 64 GB 的 provider 配置。

D 端只分配本地 HiSparse 池。PD 分离模式不能把 AscendStore、HiSparse 与 Mooncake 三者同时挂到 D。不要给 D 重复分配 MemCache 容量。

## 2. 下发启动脚本

两端沿用 Bash 脚本风格。平台须在执行前设置小写 `local_ip` 和 `nic_name`。若另开 Bash 进程执行，请先导出这两项，P 还需导出指向 worker 配置的 `MMC_LOCAL_CONFIG_PATH`。不依赖旧版 `purep-r220.sh` 或临时算子目录。

| 位置 | [prefill.sh](prefill.sh) | [decode.sh](decode.sh) |
| --- | --- | --- |
| `$1` | 本机 16 个逻辑 NPU，默认 0–15 | 本副本两个逻辑 NPU |
| `$2` | P API 端口 8100 | 本机 8200–8207，各副本不同 |
| `$3` | 保留 | 保留 |
| `$4` | 节点 rank 0 或 1 | 全局 DP rank 0–15 |
| `$5` | P0 主节点业务 IP | D0 协调业务 IP |
| `$6` | 两台 P 共用 master 端口，如 29500 | 16 个 D 副本共用 RPC 端口，如 29566 |

P0 和 P1 合起来处理一个请求。`prefill.sh` 保留平台基线的 `--api-server-count 8`。若平台不处理 P1 的 headless 启动，P1 单独将这一项替换成 `--headless`。本目录附有 [prefill-p1.sh](prefill-p1.sh) 供此情况直接使用，仅此一项不同。P0 始终用 `prefill.sh`。代理只登记 P0。

D 端每台机器的第 i 个副本使用卡 `2i,2i+1` 和端口 `8200+i`，i 从 0 到 7。D0 的全局 rank 为 i，D1 为 8+i。用对应实例的实际端口替换下方示例。预留 Mooncake 握手与控制端口 P 30000–30032、D 30200–30247，以及现场 HCCL 和 MemFabric 数据通道。

## 3. 请求路由

使用 **D-first 逐层 Push**。D 先分配目标页，P 在共享槽被复用前发送该层 KV。极光已有兼容代理时，请按下述地址关系配置。未提供代理时，在 P0 设置 `P0_IP`、`D0_IP`、`D1_IP` 为业务 IP，使用配套 vllm-ascend 示例。D 须能回连代理 9000 端口。

```bash
python3 /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py \
  --host "$P0_IP" --port 9000 --workers 1 \
  --prefiller-hosts "$P0_IP" --prefiller-ports 8100 \
  --decoder-hosts "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
                  "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" \
  --decoder-ports 8200 8201 8202 8203 8204 8205 8206 8207 8200 8201 8202 8203 8204 8205 8206 8207
```

## 4. 容量和验证

- P 保留 Eager、EPLB 16 个冗余专家、MTP 1、单批 16384 token。原池化脚本只有逐层预取。本版显式配置 4 个共享缓冲区、预取 3 层、第 0 层独立。检查 `Layerwise reuse uses one` 和两个 PP 段的日志，确认实际启用了层间复用。两台 P 提供的 128 GB 是单条长请求的起始预算。
- D 保留 TP2、DP16、MTP 5、FULL_DECODE_ONLY 和前缀缓存。HiSparse 在 Mooncake 之前，使用 BLHNC、INT8 KV 与 Indexer，开启即时 Host 镜像。按 656 字节 × 78 层 × 1,048,576 token 估算，单条主 KV 约 50 GiB。60 GiB 按每副本一条满长请求规划，实际还受 MTP、对齐、Indexer 和工作区制约。D 的 Indexer 保留在 NPU，逐出后前缀复用可能失效。
- 检查每个 D 的 `HiSparse host pool` 日志，确认至少容纳 8194 个 128-token 块，且显示 `shared by its TP ranks`。若显示 `per rank`，每台 D 仅 Host 池就需约 960 GiB，先核对版本、mp 后端及可用内存。并发初始化多个池可能争用连续物理页。调度上限 48 不代表能同时容纳 48 条满长请求。
- 先确认模型本身支持 1M、A3 arch22 INT8 C8 算子、MemFabric Trans 和 A3 AccOffload 均可用。确认 P0 和各 D 的 `/health` 就绪后，先发短请求并确认逐层传输、D 端生成及返回文本。再逐步单发 32K、128K、512K、1M。两端 Mooncake 请求超时均为 1800 秒。

```bash
curl -fsS --noproxy '*' "http://$P0_IP:9000/v1/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"glm5","prompt":"The capital of France is","max_tokens":16,"temperature":0}'
```

容量测试将 `N` 依次设为 `32768`、`131072`、`524288`、`1048544`，最后一档给输出留 32 token。核对 `usage.prompt_tokens` 和 `usage.completion_tokens`。重复 ID 用于验证容量，另用真实长文验证效果。

```bash
N=32768 python3 - <<'PY' | curl -fsS --noproxy '*' "http://$P0_IP:9000/v1/completions" -H 'Content-Type: application/json' --data-binary @-
import json, os
n = int(os.environ["N"])
print(json.dumps(dict(model="glm5", prompt=[1000] * n, max_tokens=32,
                      ignore_eos=True, temperature=0, stream=False)))
PY
```

## 5. 版本与验证边界

按本地 vllm-ascend `53936faab` 和该版本指定的 vLLM `d85892a64` 核对。仅完成离线检查，尚未在 A3 四机验证实际显存、Host 容量、通信和生成。

- [MemCache A3 独立部署与配置表](https://github.com/vllm-project/vllm-ascend/blob/53936faab3696d6ca1c0f3b3949c700a7b0f9435/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#Memcache-and-vLLM-Separated-Deployment) 和 [P 端逐层卸载](https://github.com/vllm-project/vllm-ascend/blob/53936faab3696d6ca1c0f3b3949c700a7b0f9435/docs/source/user_guide/feature_guide/layerwise_and_sparse_kv_cache_offloading.md)
- [HiSparse 指南](https://github.com/vllm-project/vllm-ascend/blob/53936faab3696d6ca1c0f3b3949c700a7b0f9435/docs/source/user_guide/feature_guide/hisparse.md) 仍列出同 TP 且两端 PP/PCP/DCP 均为 1 的限制。[该版本的 Push 握手代码](https://github.com/vllm-project/vllm-ascend/blob/53936faab3696d6ca1c0f3b3949c700a7b0f9435/vllm_ascend/distributed/kv_transfer/kv_p2p/hisparse_pd.py#L644-L659) 已允许多段 P 和不同 TP，要求双方 DCP1、D 端 PP1/PCP1，且 P 各段发送的层都能在 D 找到。现场版本需包含 `b3184d8ec` 或等效修复。上游测试覆盖 P PCP8 到 D TP8，本版 P PCP16 到 D TP2 仍需实测。
- [D 端连接器限制](https://github.com/vllm-project/vllm-ascend/blob/53936faab3696d6ca1c0f3b3949c700a7b0f9435/vllm_ascend/distributed/kv_transfer/ascend_multi_connector.py#L135-L162)、[Host 池容量检查](https://github.com/vllm-project/vllm/blob/d85892a64f90a9df1c03af975ee7010fee535c6d/vllm/v1/hisparse/layout.py#L411-L437) 和 [TP 共享条件](https://github.com/vllm-project/vllm/blob/d85892a64f90a9df1c03af975ee7010fee535c6d/vllm/v1/hisparse/runtime.py#L293-L305)
