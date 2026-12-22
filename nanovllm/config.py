import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384     # 最大批处理tokens数
    max_num_seqs: int = 512                 # 最大批处理序列数，最大并发数
    max_model_len: int = 4096               # 最大模型长度，最大上下文长度
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False             # 是否强制使用eager模式，eager模式下会在每次生成时都进行前向计算，适合小模型和低并发场景
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256           # KV缓存块大小
    num_kvcache_blocks: int = -1            # KV缓存块数量

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
