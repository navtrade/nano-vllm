```json
{
  "architectures": [
    "Qwen3ForCausalLM"
  ],
  "attention_bias": false,
  "attention_dropout": 0.0,
  "bos_token_id": 151643,
  "eos_token_id": 151645,
  "head_dim": 128,                      // 头维度
  "hidden_act": "silu",                 // silu（SwiGLU）
  "hidden_size": 1024,                  // 层间维度
  "initializer_range": 0.02,
  "intermediate_size": 3072,
  "max_position_embeddings": 40960,
  "max_window_layers": 28,
  "model_type": "qwen3",
  "num_attention_heads": 16,            // att头数
  "num_hidden_layers": 28,              // 层数
  "num_key_value_heads": 8,             // kv头数
  "rms_norm_eps": 1e-06,
  "rope_scaling": null,
  "rope_theta": 1000000,
  "sliding_window": null,
  "tie_word_embeddings": true,
  "torch_dtype": "bfloat16",
  "transformers_version": "4.51.0",
  "use_cache": true,
  "use_sliding_window": false,
  "vocab_size": 151936  
}

```
![](./image.png)

```json
// 输入 input_ids shape: [1, 128], 一个序列，这个序列128个token

        Layer (type)               Output Shape         Param #
================================================================
         Embedding-1             [1, 128, 1024]     155,582,464
Qwen3RotaryEmbedding-2  [[-1, 128, 128], [-1, 128, 128]]               0
      Qwen3RMSNorm-3             [1, 128, 1024]           1,024   # pre-norm
            Linear-4             [1, 128, 2048]       2,097,152   # q_proj  升到2048维,的线性层
      Qwen3RMSNorm-5          [1, 128, 16, 128]             128   # q_norm  query分16头，每个头128维
            Linear-6             [1, 128, 1024]       1,048,576   # k_proj  k等维度线性层
      Qwen3RMSNorm-7           [1, 128, 8, 128]             128   # k_norm  k分8头，每个头128维
            Linear-8             [1, 128, 1024]       1,048,576   # v_proj  v等维度线性层
            Linear-9             [1, 128, 1024]       2,097,152   # o_proj  加权v, 合并头
   Qwen3Attention-10      [[-1, 128, 1024], []]               0     
     Qwen3RMSNorm-11             [1, 128, 1024]           1,024   # ffn 的pre-norm
           Linear-12             [1, 128, 3072]       3,145,728   # gate_proj   门控采样
   SiLUActivation-13             [1, 128, 3072]               0                 
           Linear-14             [1, 128, 3072]       3,145,728   # up_proj     上采样到3072
           Linear-15             [1, 128, 1024]       3,145,728   # down_proj   下采样回到1024
         Qwen3MLP-16             [1, 128, 1024]               0     
Qwen3DecoderLayer-17             [1, 128, 1024]               0     # decoder完整一层
...（以上 15 个子模块 × 28 层）...
     Qwen3RMSNorm-423             [1, 128, 1024]           1,024    # 输出前的norm
      Qwen3Model-424             [1, 128, 1024]               0     
          Linear-425           [1, 128, 151936]     155,582,464   # lm_head  映射回emb大小
Qwen3ForCausalLM-426           [1, 128, 151936]               0
================================================================
Total params: 751,632,384
```

复现代码

```python
import torch
import torch.nn as nn
from collections import OrderedDict
import numpy as np
from transformers import AutoModelForCausalLM
from torchinfo import summary  # 推荐：直接支持层名与 kwargs

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B").eval()
summary(model, input_data=(torch.randint(0, 151936, (1, 128)),),
        depth=3, verbose=1, col_names=["input_size", "output_size", "num_params"])
```
