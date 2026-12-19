# GLM-5.3 W8A8C8 · Atlas A3 · P/D 分离

**[四机 1M 使用说明与池化配置](1m/hisparse/README.md)**。1M HiSparse 从 135000 带池化脚本派生。原来的 1M 脚本单独归档，P、D 请按行配套。

| 上下文 | 用途 | Prefill | Decode | 路由 |
| --- | --- | --- | --- | --- |
| 1048576 | P 逐层卸载 + D HiSparse | [PP2 PCP16 TP1](1m/hisparse/prefill.sh) | [TP2 DP16，60 GiB/副本](1m/hisparse/decode.sh) | D-first Push |
| 135000 | [带池化基线](128k/pooled/README.md) | [PP2 PCP16 TP1](128k/pooled/prefill.sh) | [TP2 DP16](128k/pooled/decode.sh) | D-first Push |
| 135000 | 无池化基线 | [PP2 PCP16 TP1](128k/original/prefill.sh) | [TP2 DP16](128k/original/decode.sh) | P-first Pull |
| 135000 | 无池化基线派生的 HiSparse | [PP2 PCP16 TP1](128k/hisparse/prefill.sh) | [TP2 DP16，16 GiB/副本](128k/hisparse/decode.sh) | P-first Pull |
| 1048576 | 历史原始脚本 | [PP2 PCP16 DCP16](1m/original/prefill.sh) | [TP8 DP4 DCP8](1m/original/decode.sh) | P-first Pull |

三套 standalone 配置与各自的脚本放在同一目录。按部署场景选择 [135000 带池化](128k/pooled/)、[1M HiSparse HCCS](1m/hisparse/) 或 [1M HiSparse RDMA](1m/hisparse/rdma/)。

带池化基线及其 1M 派生版由平台传入小写 `local_ip`、`nic_name`，standalone 池由极光管理。1M 派生版在 P 端启用共享缓冲区，D 端使用本地 HiSparse Host 池。两端显式配置 DCP1、块大小 128。配置仓库默认按 A3 超节点内 HCCS 编写。

135000 无池化基线及对应的 HiSparse 使用 `LOCAL_IP`、`NIC_NAME`。其 HiSparse 版本沿用图模式、EPLB、MTP 和调度上限，D 端使用 BLHNC，P/D 走 MemFabric `device_rdma`。按 78 层、每 token 每层 656 字节估算，135000 的主 KV 约 6.45 GiB。实际容量受页布局、MTP、Indexer 和可用内存限制。

历史 1M 原始脚本另有 `purep-r220.sh` 和临时算子库依赖。当前 1M 派生版无需这些路径。上述 HiSparse 配置尚未在 A3 集群实测。

## 135000 Pull 版本参考资料

- [Ascend HiSparse 使用说明与 P/D Pull 约束](https://github.com/vllm-project/vllm-ascend/blob/ee09cf660bd3c8ed8d7ba35d3c993d634224f069/docs/source/user_guide/feature_guide/hisparse.md)
- [Ascend MemFabric 传输协议](https://github.com/vllm-project/vllm-ascend/blob/ee09cf660bd3c8ed8d7ba35d3c993d634224f069/vllm_ascend/distributed/kv_transfer/utils/memfabric_transfer_engine.py)
- [vLLM Host 容量检查](https://github.com/vllm-project/vllm/blob/bbeefbde4d0914d96e92674cce4458e0bcce4b22/vllm/v1/hisparse/layout.py#L339-L438) · [TP 共享条件](https://github.com/vllm-project/vllm/blob/bbeefbde4d0914d96e92674cce4458e0bcce4b22/vllm/v1/hisparse/runtime.py)
