H2D 拷贝 = Host to Device，即数据从主机内存（CPU RAM）传送到设备显存（GPU HBM）。

对应的方向命名：

缩写	全称	方向
H2D	Host → Device	内存 → 显存
D2H	Device → Host	显存 → 内存
D2D	Device → Device	显存 → 显存
H2H	Host → Host	内存 → 内存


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

---

```
总全局缓存kv_cache布局shape:
[
    2,
    num_hidden_layers,
    num_kvcache_blocks, # 总可用的物理块数量
    block_size,
    num_kv_heads_per_rank,
    head_dim
]

单个token的k或v表示
kv_cache[
    K或V,
    Transformer层,
    物理块号,       # 物理块号
    块内位置,
    KV Head,
    Head维度
]
如 kv_cache[0, 5, 12, 37]，表示：
第 5 层
第 12 个物理块
块内第 37 个 token
对应的 K 值
所包含的所有 KV Head 和 head dimension
```