# GLM-5.3 W8A8C8 · A2 八机 P/D 分离

取自上游教程 §5.1.3 的 A2 普通 P/D 配置。每台 8 × 64 GB，所有节点使用相同软件、模型和可互通的网络。教程按 v0.30.0 维护线部署，需包括该场景的修复。启动前按上游 §4 准备 A2 镜像，每台 P 安装 fastokens。三份引擎与启动器文件逐块摘自上游，代理额外加了 Bash shebang。[固定版本原文](https://github.com/vllm-project/vllm-ascend/blob/2861c3c929f6461636dd36606c4ef5a062e33491/docs/source/tutorials/models/GLM5.2.md#glm53-pd-a2)

| 节点 | 拓扑 | 服务 |
| --- | --- | --- |
| P0–P3 | 一组 P，DP1、TP1、PCP8、PP4，层划分 20/20/20/18 | P0 提供 8077，其余 headless |
| D0–D3 | DP16、TP2，每机 4 个 DP rank | 每机 10010–10013 |
| 可访问全部端点的主机 | 官方示例代理 | 8000 |

## 上卡步骤

将本目录放在各节点。在 P 脚本中填写 P0 IP、网卡和完整权重路径。在 D 脚本中填写当前节点 IP、网卡和相同权重路径。按所在镜像确认 set_env.sh 和代理 Python 文件的位置。预留 29501、12980、12990 以及 API、代理和基于 30000/30100 派生的 Mooncake 端口。在对应节点分别执行以下命令，替换尖括号占位符，保持进程运行。

~~~bash
# D0: DP ranks 0-3
python launch_online_dp.py --script ./start_d_engine.sh --dp-size 16 --tp-size 2 --dp-size-local 4 --dp-rank-start 0 --dp-address "<DECODE_NODE0_IP>" --dp-rpc-port 12990 --vllm-start-port 10010

# D1: DP ranks 4-7
python launch_online_dp.py --script ./start_d_engine.sh --dp-size 16 --tp-size 2 --dp-size-local 4 --dp-rank-start 4 --dp-address "<DECODE_NODE0_IP>" --dp-rpc-port 12990 --vllm-start-port 10010

# D2: DP ranks 8-11
python launch_online_dp.py --script ./start_d_engine.sh --dp-size 16 --tp-size 2 --dp-size-local 4 --dp-rank-start 8 --dp-address "<DECODE_NODE0_IP>" --dp-rpc-port 12990 --vllm-start-port 10010

# D3: DP ranks 12-15
python launch_online_dp.py --script ./start_d_engine.sh --dp-size 16 --tp-size 2 --dp-size-local 4 --dp-rank-start 12 --dp-address "<DECODE_NODE0_IP>" --dp-rpc-port 12990 --vllm-start-port 10010

# P0: API server and TP rank-group leader
bash start_p_engine.sh 0 8077 "<PREFILL_NODE0_IP>" 0,1,2,3,4,5,6,7

# P2: second TP rank-group leader
bash start_p_engine.sh 2 8077 "<PREFILL_NODE2_IP>" 0,1,2,3,4,5,6,7

# P1: headless partner of P0
bash start_p_engine.sh 1 8077 "<PREFILL_NODE1_IP>" 0,1,2,3,4,5,6,7

# P3: headless partner of P2
bash start_p_engine.sh 3 8077 "<PREFILL_NODE3_IP>" 0,1,2,3,4,5,6,7
~~~

P0 与 16 个 D 端点均可查询模型，P1–P3 日志显示已加入后，在 proxy.sh 填写五台主机的 IP，运行以下命令。

~~~bash
bash proxy.sh
~~~

在另一终端通过代理验证。

~~~bash
PROXY_IP="<PROXY_IP>"
curl --noproxy '*' "http://${PROXY_IP}:8000/v1/models"
curl --noproxy '*' "http://${PROXY_IP}:8000/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "glm",
    "messages": [{"role": "user", "content": "What is 12 times 7?"}],
    "max_tokens": 128,
    "temperature": 0
  }'
~~~

成功判据为代理返回请求结果、P 侧处理 prefill、D 侧完成后续 token 并有 KV 交接证据。如 P 报 local DP rank 缺失，核对所有节点的已安装版本与上游兼容说明。[上游排障记录](https://github.com/vllm-project/vllm-ascend/blob/2861c3c929f6461636dd36606c4ef5a062e33491/docs/source/tutorials/models/GLM5.2.md#glm53-a2-rc1-compatibility)

配置及启动器的上游许可证见 [LICENSE](LICENSE)。
