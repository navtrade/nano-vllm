import pickle
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model


class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event

        # torch.distributed使用任何分布式功能前，
        # 必须调用 init_process_group() 初始化默认进程组（World）。
        # 该函数会阻塞直到所有进程加入。
        # 初始化 NCCL 张量并行组
        dist.init_process_group("nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank)
        torch.cuda.set_device(rank)

        # 临时切换默认 dtype 和 device，加载模型到cuda，后面再切回去cpu
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.dtype)
        torch.set_default_device("cuda")
        self.model = Qwen3ForCausalLM(hf_config)
        load_model(self.model, config.model)
        self.sampler = Sampler()

        # 预热 CUDA，会构造一批全零序列，执行一次真实的 Prefill，主要解决：
        # 首次 CUDA kernel 编译或加载可能产生额外开销
        # 正确初始化 CUDA allocator
        # 触发模型显存分配
        # 为之后的 KV Cache 显存统计提供基准
        self.warmup_model() 

        # 预热后再根据实际峰值显存分配 KV Cache    
        # 会估算剩余显存并计算可用 KV Cache 块数   
        # block_bytes = 2 × 层数 × block_size × 每卡 KV head 数 × head_dim × dtype字节数
        self.allocate_kv_cache()    
        if not self.enforce_eager:
            self.capture_cudagraph() # 捕获常用 batch size 的 CUDA Graph

        # 切回cpu
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        if self.world_size > 1:
            if rank == 0:
                # 主进程创建共享内存，并在所有进程之间同步
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")
                self.loop() # 子进程进入循环，等待主进程的调用

    def exit(self):
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        dist.destroy_process_group()

    def loop(self):
        while True:
            method_name, args = self.read_shm() # 阻塞等待主进程写入共享内存
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        self.event.wait() # 阻塞
        # 共享内存布局 [4字节：pickle 数据长度][pickle 编码的方法名和参数]
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)  # 主进程写共享内存
        method = getattr(self, method_name, None)
        return method(*args)

    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        seq_len = min(max_num_batched_tokens, max_model_len)
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
        for seq in seqs:
            seq.num_scheduled_tokens = seq_len
        self.run(seqs, True)
        torch.cuda.empty_cache()

    def allocate_kv_cache(self):
        config = self.config
        hf_config = config.hf_config
        free, total = torch.cuda.mem_get_info()
        used = total - free
        # 预热阶段模型曾达到的峰值显存占用
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        # 当前模型和其他对象实际占用的显存
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]

        # 如果启用了张量并行，每张 GPU 不需要保存完整的 KV head
        num_kv_heads = hf_config.num_key_value_heads // self.world_size

        # head_dim 优先读取配置中的 head_dim；如果没有该字段，则使用hidden_size / num_attention_heads
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        
        # 计算一个 KV Cache 块占用多少字节，dtype.itemsize：每个浮点数占用的字节数，例如 FP16 为 2 字节
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * hf_config.dtype.itemsize
        
        # 计算能分配多少块
        # - peak + current 可以理解为：减去预热峰值时可能占用的额外显存，保留当前实际模型显存占用
        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        assert config.num_kvcache_blocks > 0

        # kv_cache物理布局，创建了全局缓存，torch.empty() 不会初始化内容，只会预留显存
        # 其中num_kvcache_blocks是总可用的物理块数量
        self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim)
        layer_id = 0

        # 然后遍历模型模块，将每层 Attention 的缓存绑定到对应位置：
        # 把全局kv_cache所有物理块，分给模型的每一层的attr模块，每层独立读写自己的 K/V
        # 因此模型中的 Attention.forward() 无需手动传递完整 KV Cache，
        # 只需通过全局 Context 得到：当前写入位置；有效上下文长度；物理块表
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                # shape = (num_kvcache_blocks, block_size, num_kv_heads, head_dim,)
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1

    def prepare_block_tables(self, seqs: list[Sequence]):
        '''
        把 batch 中每条序列的 block_table 整理成规整的二维张量，
        供 FlashAttention 查 KV cache 使用
        prepare_prefill 中只在命中 prefix cache 时调用，因为只有存在已缓存的历史 KV 时，flash_attn_varlen_func 才需要 block_table 去读取这些历史块；没有缓存时直接把当前计算出的 K/V 传进去即可
        prepare_decode 中总是调用

        序列 A block_table = [3, 7]
        序列 B block_table = [1, 4, 8]
        整理为：
        [
            [3, 7, -1],
            [1, 4,  8]
        ]
        '''
        max_len = max(len(seq.block_table) for seq in seqs)

        # GPU 上的张量必须是矩形，较短的序列用 -1 补齐
        # 为什么用 -1 而不是 0？0 是合法的物理块号；-1 是非法块号，表示“无效”。
        # FlashAttention 不会访问超出 context_lens 的块，因此这些 -1 理论上不会被真正读取；
        # 它们只是占位，并可在调试时暴露越界访问
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        # 得到形状为 [batch_size, max_len] 的 int32 张量
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    def prepare_prefill(self, seqs: list[Sequence]):
        '''
        ModelRunner 在 prefill 阶段（prompt 预填充）前调用的输入准备函数。
        它把一批 Sequence 中本次要计算的 token 拼成扁平张量，
        同时计算 KV cache 写入位置和注意力所需的变长序列元信息，
        最后通过 set_context 把这些元信息写入全局上下文，
        供模型各层 attention 使用。
        returns:
            input_ids: torch.Tensor - 本次要计算的 token id，形状 [num_scheduled_tokens]
            positions: torch.Tensor - 本次要计算的 token 的绝对位置，形状 [num_scheduled_tokens]

        序列 A: [a1, a2]
        序列 B: [b1, b2, b3]
            ↓
        input_ids: [a1, a2, b1, b2, b3]
        '''
        input_ids = []  # shape: [num_scheduled_tokens] 总token数
        positions = []  # 总token数

        # FlashAttention 的 varlen 接口需要
        # 两条序列分别计算 2 和 3 个 token: cu_seqlens_q = [0, 2, 5]
        # 含义是第一条序列: [0, 2)第二条序列: [2, 5)
        cu_seqlens_q = [0] 
        cu_seqlens_k = [0] 
        max_seqlen_q = 0
        max_seqlen_k = 0

        # 每个 token 的 K/V 在全局 KV cache 里占一个一维槽位（slot），
        # slot_mapping 记录的是“本次这批 token 的每个 token 应该写到哪个 slot
        # slot_mapping[idx] 给出了第 idx 个 query token 的 K/V 写入地址。
        # Attention 层会调用 store_kvcache()，把当前计算出的 K/V 写入该位置。
        slot_mapping = []
        block_tables = None
        for seq in seqs:
            # 已经缓存在 KV cache 中的 token 数（prefix caching 命中的前缀长度）；普通 prefill 为 0。
            start = seq.num_cached_tokens
            # 本次要计算的 query token 数；prefill 时可能等于或小于剩余 prompt 长度（chunked prefill）
            seqlen_q = seq.num_scheduled_tokens
            end = start + seqlen_q
            seqlen_k = end


            input_ids.extend(seq[start:end]) # 已缓存的前缀不重复计算
            positions.extend(range(start, end))

            # FlashAttention varlen 接口要求的累积长度数组，首元素为 0；
            # 第 i 条序列的区间是 [cu[i], cu[i+1])
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)

            # 用于 FlashAttention 选择 kernel。
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)

            if not seq.block_table:    # warmup
                continue

            # [0, start)命中缓存，不用再计算
            # [start, end) 是本次要计算的 query token，它们的 K/V 需要写入 cache
            start_block = start // self.block_size
            end_block = (end + self.block_size - 1) // self.block_size

            # start_block, end_block 是本次需计算的逻辑块号，
            # seq.block_table[i] 给出逻辑块 i 对应的物理块号。
            for i in range(start_block, end_block): 
                slot_start = seq.block_table[i] * self.block_size
                # 首尾可能同块
                if i == start_block:   # 首块
                    slot_start += start % self.block_size # 首块跳过缓存的token
                if i != end_block - 1: # 末块
                    slot_end = seq.block_table[i] * self.block_size + self.block_size
                else:                  # 中间块
                    slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size # 只写到本次结束位置，多出的槽位不动
                # 结果 slot_mapping 的长度与 input_ids 一致，
                # 一一对应每个 query token 写入 KV cache 的位置，
                # 供 store_kvcache 使用。
                slot_mapping.extend(range(slot_start, slot_end))
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # prefix cache
            block_tables = self.prepare_block_tables(seqs)

        # 搬到gpu
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        '''
        decode 阶段每条序列每步只生成 1 个 token，
        因此它只负责打包每个序列的“当前最后一个 token”
        及其位置、累计长度、KV cache 写入槽位和块表。
        returns:
            input_ids: torch.Tensor - 本次要计算的 token id，形状 [batch_size]
            positions: torch.Tensor - 本次要计算的 token 的绝对位置，形状 [batch_size]
        '''
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        for seq in seqs:
            input_ids.append(seq.last_token) # 每条序列本步要计算的那个 token
            positions.append(len(seq) - 1) # 该 token 的绝对位置，供 RoPE 使用
            context_lens.append(len(seq))  # 该序列本步结束后 KV cache 的有效长度
            # 该 token 的 K/V 要写入 KV cache 的物理槽位
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens  - 1)
        
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        
        # decode 阶段每个新 token 都要读取该序列之前所有的 K/V
        block_tables = self.prepare_block_tables(seqs)
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = [seq.temperature for seq in seqs]
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        # input_ids.size(0) 获取batch_size大小
        # CUDA Graph 主要优化 Decode，Prefill 不复用 Graph
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            bs = input_ids.size(0)
            context = get_context()
            # 执行时使用最接近且不小于实际 batch size 的图，如batch实际为6，选择8
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            graph_vars = self.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            graph.replay()
            # 只使用实际batch输出，如前 6 个有效输出
            return self.model.compute_logits(graph_vars["outputs"][:bs]) 

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        '''
        整个执行器的统一入口
        '''
        # prefill 阶段把一批序列的本轮要计算的 token 拼成扁平张量,不包括已缓存的前缀
        # decode 阶段每条序列只计算一个 token
        # input_ids: [N]，本轮所有序列的待计算 token 总数
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)

        # 主进程计算采样温度，子进程不需要
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None

        # 计算下一个预测token的logits, shape [batch_size, vocab_size]
        # prefill阶段每条序列可能计算多个token，因此batch_size等于本轮所有序列的待计算token总数
        # decode阶段每条序列只计算一个token，因此batch_size等于当前运行的序列数
        logits = self.run_model(input_ids, positions, is_prefill)

        # 采样每个序列的下一个token_id，主进程负责采样， shape [batch_size]
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
        reset_context()
        return token_ids

    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        # 为以下batch_size建图：1, 2, 4, 8, 16, 32, ..., max_num_seqs
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
