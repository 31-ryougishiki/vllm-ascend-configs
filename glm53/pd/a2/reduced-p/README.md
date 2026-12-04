# GLM-5.3 单机减层 Prefill · PCP8 / PP1

适用于单机八张 A2（参考规格每卡 64 GB）。八张卡组成一个 Prefill 实例，DP1、TP1、PCP8、PP1，启用 EP；保留 MooncakeConnectorV2 的 kv_producer 身份。减层目录默认取前八层，覆盖三个 dense 层、五个 MoE 层以及 full/shared indexer，供算子联调。以下为待 A2 验证的派生配置。[官方基线](../official/README.md)

## 准备权重

在可访问完整本地 ModelSlim 权重的容器内执行。脚本读取 safetensors 并保留真实前缀权重、全局权重、量化描述和分词器。输出目录须为源目录外的新路径。下例对应公开 W8A8C8；自有普通 W8A8 使用自己的源目录和下文的 W8A8 启动文件。默认层数可调整，须保留 MoE 层才能覆盖 MoE 测试。

~~~bash
git clone -b feat/glm53-a2-reduced-layers https://github.com/31-ryougishiki/vllm-ascend.git glm53-tools
git -C glm53-tools checkout --detach 7f16aeae269f7b5e750eed01176ab76285fdb816
python glm53-tools/examples/glm53_a2/prepare_checkpoint.py /models/GLM-5.3-w8a8c8 /models/glm53-8l --layers 8
python -c 'import json; c=json.load(open("/models/glm53-8l/config.json")); print(c["num_hidden_layers"], c["num_nextn_predict_layers"], c.get("indexer_types"))'
~~~

默认应为 8 层、0 个 next-token prediction 层。上游的 PP4 层划分、跨机 rendezvous 和 MTP 参数已移除。两份 P 脚本沿用官方 P 的调度配置：`--max-model-len 200000`、`--max-num-batched-tokens 8192`、`--max-num-seqs 64`，并沿用 eager 模式和 0.92 显存比例。单机 P 在 TP1 下存在复制权重，实际显存以各 rank 的加载记录为准。

## 启动 P 并验收

准备与权重匹配的 A2 vLLM-Ascend 软件栈、Mooncake 和 fastokens，检查 npu-smi info、网卡、CANN set_env.sh 路径及模型目录。进入本目录，在当前节点替换 IP、端口、网卡和权重路径，按 checkpoint 选择一条。

~~~bash
P_IP="<当前节点业务IP>"
NIC="<业务网卡>"
# 官方 ModelSlim W8A8C8，attention 与 indexer 都使用 int8 KV
bash start_p_engine.sh "$P_IP" 8077 "$NIC" /models/glm53-8l

# 普通 ModelSlim W8A8，缓存类型由引擎按模型默认值选择
bash start_p_w8a8.sh "$P_IP" 8077 "$NIC" /models/glm53-w8a8-8l
~~~

先检查服务和 worker 拓扑，再用代理相同的 Prefill 请求结构发一个 token。以下命令在 P 节点的第二个终端执行。若没有 D，单次请求仅用于检查 producer，避免循环发送导致待交接的 KV 占用缓存。

~~~bash
curl --noproxy '*' -fsS http://127.0.0.1:8077/v1/models
curl --noproxy '*' -fsS http://127.0.0.1:8077/v1/completions \
  -H 'Content-Type: application/json' -H 'X-Request-Id: glm53-p-only-001' \
  -d '{"model":"glm","prompt":"Hello from Atlas","max_tokens":1,"min_tokens":1,"stream":false,"kv_transfer_params":{"do_remote_decode":true,"do_remote_prefill":false,"remote_engine_id":null,"remote_block_ids":null,"remote_host":null,"remote_port":null}}'
~~~

记录 8 个 worker 的 PCP rank、各卡峰值显存、模型 ID、首个请求状态和返回的 kv_transfer_params。只有模型列表可访问时，标为「服务就绪」；请求成功且有有效交接元数据时，可标为「P 侧已验证」。

## 验证目标层的算子表现

接入候选算子后，用同一份减层权重分别运行原生实现和候选实现。两次回放同一批业务请求，固定输入长度、并发与到达顺序，保持前缀缓存命中条件一致。8192 是一次调度的 token 预算上限，每次实际调度量取决于请求和缓存状态。在同一层、同一 PCP rank 记录本轮实际 token 数、算子输入 shape、dtype、布局及 kernel 耗时；MoE 再记录本地各专家的 token 数。按相同输入形状比较输出误差和耗时。上面的短请求只验服务就绪。

## 与 D 联调时的配置

两份脚本沿用官方目标 D 的 DP16/TP2 声明，这只是对端拓扑。部署对端时，D 须使用相同减层权重、分词器、KV 与 indexer dtype、对应的 vLLM/插件版本，关闭 MTP，并在 D 的 kv_transfer_config 中把 prefill 改为 dp_size=1、tp_size=1、pp_size=1、pcp_size=8，删除 pp_layer_partition。按实际 D 的 DP/TP 同步更新两端的 decode 描述与代理端点。不要将本 P 接到运行完整 78 层或另一种 KV dtype 的 D。通过代理完成多 token 生成且 D 侧确认接收 KV 后，才记录 P/D 端到端结果。

[减层工具的固定版本](https://github.com/31-ryougishiki/vllm-ascend/tree/7f16aeae269f7b5e750eed01176ab76285fdb816/examples/glm53_a2) · [上游代理请求结构](https://github.com/vllm-project/vllm-ascend/blob/2861c3c929f6461636dd36606c4ef5a062e33491/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py)
