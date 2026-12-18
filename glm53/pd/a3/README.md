# GLM-5.3 W8A8C8 · Atlas A3 · P/D 分离

同一行的 P、D 配套使用。原始脚本按现场文本归档，保留环境变量、平台参数、路径和端口。HiSparse 版面向支持 A3 INT8 C8 的 Model Runner V2，采用 P 先处理请求、D 拉取 KV 的 Pull 模式。

| 最大长度 | 原始脚本 | HiSparse 脚本 | P 端 | D 端 | 每个 D 副本的 Host 池 |
| --- | --- | --- | --- | --- | --- |
| 1048576 | [P](1m/original/prefill.sh) · [D](1m/original/decode.sh) | [P](1m/hisparse/prefill.sh) · [D](1m/hisparse/decode.sh) | PP2、PCP16、DCP16、TP1，Eager | TP8、DP4，DCP8 改为 1，关闭前缀缓存 | 56 GiB |
| 135000 | [P](135000/original/prefill.sh) · [D](135000/original/decode.sh) | [P](135000/hisparse/prefill.sh) · [D](135000/hisparse/decode.sh) | PP2、PCP16、TP1，FULL_AND_PIECEWISE | TP2、DP16，沿用默认 DCP1，开启前缀缓存 | 16 GiB |

## 相对原始脚本的改动

- 两端显式指定 `--block-size 128`。MooncakeConnectorV2 将 `use_ascend_direct` 换为 `transfer_backend=memfabric` 和 `memfabric_transfer_protocol=device_rdma`，按 A3 跨机 RDMA 环境编写。两端沿用默认 `use_layerwise=false`，P 端继续用 HND 和普通 Mooncake 生产者，端口 30000。
- D 端使用 BLHNC，补入 P 端已有的 MemFabric 库路径。MultiConnector 依次配置 HiSparseConnector、MooncakeConnectorV2。前者采用 MemFabric 做 Host 映射，后者保留 30200 端口。沿用默认的即时 Host 镜像。
- 仅 1M 组将 D 端 DCP 从 8 改为 1，满足 HiSparse Pull 对 D 端 PCP1、DCP1 的要求。保留原始 P 端的 DCP16 和两端的交织粒度。D 端每个 TP rank 的 Indexer 显存需求可能增加。
- 保留权重、INT8 KV 和 Indexer、图模式、EPLB、MTP、调度上限、显存利用率和平台位置参数。未引入新的代理或额外卸载连接器。

## 使用与容量

通过 Bash 执行。提前设置 `LOCAL_IP`、`NIC_NAME`，沿用平台原有的六个参数。P 的第 4 至 6 位为节点 rank、P 主节点地址和端口，D 对应 DP rank、DP 协调地址和 RPC 端口。135000 组沿用原文，无 shebang，请用 `bash 脚本路径 ...`。流量继续走 P-first Pull 代理。

1M 组 P 依赖 `/etc/profile.d/purep-r220.sh`，D 依赖 `/tmp/c06677a4-three-pr-20261205/` 下的 QSFA 和 MLA 算子库。任一库缺失时原有检查会以 71 退出。该目录和 profile 由现场提供。两组 HiSparse 环境均需支持 A3 的 arch22 算子、MemFabric Offload/Trans 和所选链路，核实镜像中的 A3 AccOffload 扩展以及设备 RDMA 可用性。

Host 池为起始预算。按每层每个 token 656 字节、78 层主模型、每块 128 个 token 和 2 个保留块估算，单条 1M 约需 50 GiB，单条 135000 约需 6.45 GiB。56 和 16 GiB 分别约能容纳 1 和 2 条互不共享的满长请求。实际受 MTP、页布局、可分配内存和设备缓存限制。保留的 `--max-num-seqs 48` 是调度上限，不保证同时运行 48 条满长请求。

启动时查看 `HiSparse host pool` 日志，确认容量和 TP 共享方式。若同一 TP 组共享，按每个 DP 副本计一次。若按 rank 分配，物理内存预算还需乘以 TP 大小。先通过代理验证一条短请求能返回文本并确认 D 端完成 KV 拉取，再逐步增加长度和并发。

以上是配置与源码核对，尚未在现场镜像或 A3 集群运行。

## 核对依据

- [Ascend HiSparse 使用说明与 P/D Pull 约束](https://github.com/vllm-project/vllm-ascend/blob/ee09cf660bd3c8ed8d7ba35d3c993d634224f069/docs/source/user_guide/feature_guide/hisparse.md)
- [Ascend MemFabric 传输协议](https://github.com/vllm-project/vllm-ascend/blob/ee09cf660bd3c8ed8d7ba35d3c993d634224f069/vllm_ascend/distributed/kv_transfer/utils/memfabric_transfer_engine.py)
- [vLLM Host 容量检查](https://github.com/vllm-project/vllm/blob/bbeefbde4d0914d96e92674cce4458e0bcce4b22/vllm/v1/hisparse/layout.py#L339-L438) · [TP 共享条件](https://github.com/vllm-project/vllm/blob/bbeefbde4d0914d96e92674cce4458e0bcce4b22/vllm/v1/hisparse/runtime.py)
