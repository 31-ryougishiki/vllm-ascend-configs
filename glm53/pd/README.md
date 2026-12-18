# GLM-5.3 PD 分离配置

| EPLB 通信器 | Prefill | Decode |
| --- | --- | --- |
| `torch_gloo` | [gloo/prefill.sh](gloo/prefill.sh) | [gloo/decode.sh](gloo/decode.sh) |
| `hixl` | [hixl/prefill.sh](hixl/prefill.sh) | [hixl/decode.sh](hixl/decode.sh) |

[vLLM Ascend 官方 EPLB 文档](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/expert_parallelism_load_balancer.html#eplb-communicator-selection)

## GLM-5.3 · Atlas A2

- [官方普通 P/D 分离启动配置，四台 P 加四台 D](a2/official/README.md)
- [减层单机 P，PCP8、PP1，W8A8 或 W8A8C8](a2/reduced-p/README.md)
- [CATLASS 算子与远程 A2 开发测试任务](../catlass-a2/README.md)

## GLM-5.3 · Atlas A3

- [W8A8C8 P/D 原始配置与 HiSparse 最小改动版，1048576 和 135000 两组](a3/README.md)
