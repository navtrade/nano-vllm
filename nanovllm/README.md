```python
# kv cache 物理布局
self.kv_cache = torch.empty(2, num_layers, num_kvcache_blocks, block_size, num_kv_heads, head_dim)

对单层来说，形状是 [num_blocks, block_size, num_kv_heads, head_dim]。把前两个维度展平，就得到一维的槽位数组：

slot 编号:  0, 1, ..., block_size-1 | block_size, ..., 2*block_size-1 | ...
对应:       物理块 0 的槽位            | 物理块 1 的槽位              | ...

slot=物理块号×block_size+块内偏移

seq.block_table[i] 表示逻辑块 i 放在哪个物理块。逻辑块是 token 位置上的分块：
逻辑块 0: token 0 .. block_size-1
逻辑块 1: token block_size .. 2*block_size-1

物理块由调度器分配，可以是不连续的，所以必须通过 block_table 查表。

```

---

```
设 block_size = 4，block_table = [2, 0, 1]（逻辑块 0→物理块 2，逻辑块 1→物理块 0，逻辑块 2→物理块 1），物理块 0/1/2 分别对应 slot 0-3 / 4-7 / 8-11。

逻辑 token 与 slot 的对应关系：

token 0,1,2,3  -> 逻辑块 0 -> 物理块 2 -> slot 8,9,10,11
token 4,5,6,7  -> 逻辑块 1 -> 物理块 0 -> slot 0,1,2,3
token 8,9,10,11 -> 逻辑块 2 -> 物理块 1 -> slot 4,5,6,7
```