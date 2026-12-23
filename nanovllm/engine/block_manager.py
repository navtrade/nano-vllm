from collections import deque
import xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence


class Block:

    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_count = 0
        self.hash = -1
        self.token_ids = []

    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:

    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size
        # 物理块号列表
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = dict()
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    def _allocate_block(self) -> int:
        block_id = self.free_block_ids.popleft()
        block = self.blocks[block_id]
        assert block.ref_count == 0
        # 如果该块之前有哈希值（被用过），并且该哈希值仍然映射到当前块号（防hash冲突），则从哈希映射中删除该条目
        if block.hash != -1 and self.hash_to_block_id.get(block.hash) == block_id:
            del self.hash_to_block_id[block.hash]
        block.reset()
        self.used_block_ids.add(block_id)
        return block_id

    def _deallocate_block(self, block_id: int):
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    def can_allocate(self, seq: Sequence) -> int:
        h = -1                          # 前一个块的哈希值。第一个块没有前缀，因此用 -1 表示
        num_cached_blocks = 0           # 连续命中的缓存块数量
        num_new_blocks = seq.num_blocks # 假设先按所有块都需要新分配来计算
        # 遍历除最后一个块外的所有完整块。最后一个块可能尚未生成完整，或者仍在追加中，不参与前缀缓存匹配。
        for i in range(seq.num_blocks - 1): 
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id.get(h, -1) # 根据哈希查找之前缓存过的物理块 ID
            
            # 双重确认： 1. 未找到，2. 虽找到但可能冲突，再次比对真实token
            # 只要不匹配，就停止寻找连续前缀缓存
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                break
            # 累加连续命中的缓存块数量
            num_cached_blocks += 1 
            # 如果命中的块正在被其他序列使用，它可以共享，因此当前序列不需要额外分配该块
            if block_id in self.used_block_ids:
                num_new_blocks -= 1

        # 如果剩余的空闲块数量不足以分配新的块，则返回 -1，表示无法分配
        if len(self.free_block_ids) < num_new_blocks:  
            return -1
        return num_cached_blocks

    def allocate(self, seq: Sequence, num_cached_blocks: int):
        assert not seq.block_table
        h = -1
        # num_cached_blocks由 can_allocate()计算得出
        # 对于已经缓存的块，直接使用之前的物理块号，并增加引用计数
        for i in range(num_cached_blocks): 
            token_ids = seq.block(i)

            # 相同的本地 Token 内容但处于不同前缀位置时，不会得到相同哈希
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id[h]
            block = self.blocks[block_id]
            if block_id in self.used_block_ids:
                block.ref_count += 1 # 增加引用计数，实现多序列共享
            else:
                block.ref_count = 1 # 缓存块当前未被使用
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)
            seq.block_table.append(block_id)

        # 对于未缓存的块，分配新的物理块号，并更新引用计数和哈希映射
        for i in range(num_cached_blocks, seq.num_blocks):
            seq.block_table.append(self._allocate_block())
        seq.num_cached_tokens = num_cached_blocks * self.block_size

    def deallocate(self, seq: Sequence):
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    def can_append(self, seq: Sequence) -> bool:
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

    def may_append(self, seq: Sequence):
        if len(seq) % self.block_size == 1:
            seq.block_table.append(self._allocate_block())

    def hash_blocks(self, seq: Sequence):
        '''
        用于计算新生成或新调度的完整 Token 块哈希，并更新前缀缓存索引。
        Args:
            seq (Sequence): 需要计算哈希的序列对象。
        '''
        # 已经缓存的 Token 所属的第一个未计算块
        start = seq.num_cached_tokens // self.block_size

        # 本次调度后完整覆盖的块结尾。
        end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size
        if start == end: return # 没有新完整块时直接返回

        # 如果前面已有块，就使用前一个物理块的哈希作为前缀
        # 如果是第一个块，就使用 -1 表示没有前缀
        h = self.blocks[seq.block_table[start - 1]].hash if start > 0 else -1


        for i in range(start, end):
            block = self.blocks[seq.block_table[i]] # 取出当前逻辑块对应的物理块对象
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block.update(h, token_ids) # 更新物理块的哈希值和Token列表
            self.hash_to_block_id[h] = block.block_id
