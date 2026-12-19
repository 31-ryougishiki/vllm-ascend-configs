# GLM-5.3 A3 · 135000 带池化基线

[Prefill](prefill.sh) 和 [Decode](decode.sh) 都配置了 AscendStoreConnector。由极光管理 standalone 池，先将下面三个模板里的 `<P0_IP>` 替换为四台机器均可访问的 P0 节点 IP。

| 配置文件 | 下发对象 | 用途 |
| --- | --- | --- |
| [mmc-meta.conf](mmc-meta.conf) | P0 的 MetaService | 通过 `MMC_META_CONFIG_PATH` 指定，端口 39100、39101、39102 |
| [mmc-local-standalone.conf](mmc-local-standalone.conf) | P0、P1 各一个独立 provider | 通过 `MMC_LOCAL_CONFIG_PATH` 指定，每个进程贡献 64 GB DRAM |
| [mmc-local.conf](mmc-local.conf) | P、D 两端的 vLLM worker | 通过 `MMC_LOCAL_CONFIG_PATH` 指定，DRAM 和 HBM 贡献均为 0，SSD 关闭 |

启动顺序为 MetaService、provider、vLLM。两个 provider 合计 128 GB 是起始预算，按实际并发和前缀命中需求调整。全池的 `world_size`、单服务容量上限和协议保持一致。默认按 A3 超节点 HCCS 使用 `device_sdma`。如果池走 NPU RDMA，两个 local 文件的协议都要改成 `device_rdma`。

平台沿用小写 `local_ip`、`nic_name` 及原有位置参数。P 端逐层预取 3 层，D 端的 AscendStore 使用非逐层模式，P/D 的 Mooncake 都启用逐层传输。基线未启用共享缓冲区卸载或 HiSparse。需要 1M 上下文时，使用[四机 HiSparse 配置](../../1m/hisparse/README.md)，该版本只有 P 端接入 MemCache。
