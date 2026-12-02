# GLM-5.3 PD 分离配置

| EPLB 通信器 | Prefill | Decode |
| --- | --- | --- |
| `torch_gloo` | [gloo/prefill.sh](gloo/prefill.sh) | [gloo/decode.sh](gloo/decode.sh) |
| `hixl` | [hixl/prefill.sh](hixl/prefill.sh) | [hixl/decode.sh](hixl/decode.sh) |

[vLLM Ascend 官方 EPLB 文档](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/expert_parallelism_load_balancer.html#eplb-communicator-selection)
