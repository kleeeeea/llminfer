在prefilll阶段，他跟decode的kv 写入行为应该不一样，能不能说一下是在行为最底层是体现在哪里，是由哪些参数驱动的，上层的scheduler又是怎么参与这个stack trace的

--

# **vLLM Prefill vs Decode：从 Scheduler 到 C++ KV Cache 写入的完整流程**

根据你这个 commit 的源码，有一个很重要的结论：

**Prefill 和 Decode 在 CPU KV Cache 的底层写入函数上，通常使用的是同一套实现。区别主要不是两个不同的写入 Kernel，而是 Scheduler 决定每轮计算多少 token，ModelRunner 决定这些 token 的位置，最终生成不同的&#x20;**`slot_mapping`**。**

你当前的堆栈是 `InprocClient → UniProcExecutor → CPUWorker → StandaloneCPUModelRunner`，因此可以直接沿着这一条实际执行路径追踪。

## **1. 一张图看懂完整流程**

**①&#x20;**`EngineCore.step()`**&#x20;— Scheduler**

`scheduler.schedule()`

决定每个请求本轮计算多少 token，并分配 KV Blocks

**②&#x20;**`StandaloneCPUModelRunner.execute_model()`

`prepare_inputs()` → `prepare_attn()`

构建 input_ids、positions、block_table、slot_mapping

**③ Qwen2Attention**

`q_proj / k_proj / v_proj`

为当前被调度的 token 生成 Q、K、V

**④ KV Cache Write**

`unified_kv_cache_update()` → `do_kv_cache_update()`

`cpu_attn_reshape_and_cache(key, value, ..., slot_mapping)`

同一个底层写入函数，写入本轮 token 的 K/V

**⑤ KV Cache Read + Attention**

`cpu_attention_with_kv_cache()`

通过 block_table 读取历史和本轮 K/V，计算 Attention Output

**⑥ Sampling + 更新 Scheduler**

`sample_tokens()` → `scheduler.update_from_output()`

产生下一 token，更新请求状态，进入下一次 step

## **2. 先比较 Prefill 和 Decode 实际发生的事情**

用你现在的真实例子：

```
block_size = 128block_table = [[1]]key_cache.shape = [341, 2, 128, 64]
```

假设 Prompt 恰好有 5 个 token，之后正常逐 token 解码，且 KV Block 不被重分配。

交互查看三次 Engine Step 的 KV 写入

Prefill

Decode 第 1 轮

Decode 第 2 轮

本轮写入 Token 数

# **1**

Attention 序列长度

# **7**

物理 Block 1 · 128 个槽位

显示槽位 0–15

0

1

2

3

4

5

6

7

8

9

10

11

12

13

14

15

本轮写入

历史 KV

尚未使用

Token Positions：`[{selected.positions}]`

Slot Mapping：`[{selected.slots}]`

示意正常无 Prefix Cache Hit、无 Speculative Decoding、单个请求连续生成的场景。新采样的 token 在下一轮 Forward 中写入其 KV。

可以看到：

| 行为          | Prefill                      | Decode         |
| ----------- | ---------------------------- | -------------- |
| 本轮 token 数  | 通常多个                         | 通常每请求一个        |
| 计算 Q/K/V    | 多个 token                     | 每请求新增的 token   |
| 写入 KV Cache | 多个槽位                         | 通常一个槽位         |
| 读取 KV Cache | 本轮及已有的 K/V                   | 历史 K/V 加当前 K/V |
| 写入算子        | `cpu_attn_reshape_and_cache` | 同一个函数          |

所以差异本质上是 **执行数据的数量和位置不同**，不是必须通过 `if prefill: ... else: ...` 选择两个写入函数。

## **3. 最上层：Scheduler 如何驱动这种差异？**

源码：

[scheduler.py：Scheduler.schedule()](https://github.com/kleeeeea/vllm_fork/blob/58142d63dd7c913ca852af1593d0deb606124a3d/vllm/v1/core/sched/scheduler.py?utm_source=chatgpt.com#L739-L754)

这个函数有一段特别值得注意的注释：

```
# There's no "decoding phase" nor "prefill phase" in the scheduler.# Each request just has the num_computed_tokens and# num_tokens_with_spec.
```

也就是说，vLLM V1 Scheduler 采用一种统一的 token 调度逻辑，而不是简单的 `if prefill / else decode`。

### **Prefill 情况**

假设：

```
request.num_tokens = 5request.num_computed_tokens = 0
```

那么需要计算：

```
num_new_tokens = 5 - 0  # 5
```

Scheduler 为这个请求安排 5 个 token。

### **Decode 情况**

Prompt 的 5 个 token 已经计算完毕，Sampler 产生了一个新 token，加入请求状态。

这时：

```
request.num_tokens = 6request.num_computed_tokens = 5
```

Scheduler 再算：

```
num_new_tokens = 6 - 5  # 1
```

因此在最常见的 Decode 情况中，只安排一个 token。

真实源码还会考虑 speculative tokens、token budget、chunked prefill、encoder 输入等约束。例如对于 Running Request，在第 848 行附近：

```
num_new_tokens = (    request.num_tokens_with_spec    + request.num_output_placeholders    - request.num_computed_tokens)
```

然后，Scheduler 申请相应的 KV Cache 空间：

```
new_blocks = self.kv_cache_manager.allocate_slots(    request,    num_new_tokens,    num_lookahead_tokens=self.num_lookahead_tokens,)
```

源码位置：[KV Cache Block Allocation](https://github.com/kleeeeea/vllm_fork/blob/58142d63dd7c913ca852af1593d0deb606124a3d/vllm/v1/core/sched/scheduler.py?utm_source=chatgpt.com#L920-L930)。

`allocate_slots()`**&#x20;不负责计算 K/V。** 它负责为新计算的 tokens 确保有可用的 KV Cache 容量，并管理 Block 分配。

这里要区分两个数量：

- `num_new_tokens`：本轮要计算多少个 token。
- `new_blocks`：为了容纳这些 token，实际额外分配了多少个物理 Block。

例如你的 Block Size 为 128，Prompt 5 个 token 写入 Block 1 后，下一次 Decode 可以继续写 Block 1 的槽位 5，通常不需要再申请一个新 Block。

## **4. ModelRunner：把 Scheduler 的决策变成实际内存地址**

Scheduler 只是告诉 Worker：

> 这个 Request 需要计算 5 个 token，并且已经分配了相应的 KV Blocks。

真正把这些信息转换成 Tensor 的是：

[StandaloneCPUModelRunner.prepare_inputs() / prepare_attn()](https://github.com/kleeeeea/vllm_fork/blob/58142d63dd7c913ca852af1593d0deb606124a3d/vllm/v1/worker/cpu/standalone_model_runner.py?utm_source=chatgpt.com#L785-L915)

你的调用栈中 `[18] StandaloneCPUModelRunner.execute_model()` 在真正进入：

```
model_output = self.model(**model_inputs)
```

之前，已经完成：

```
input_batch = self.prepare_inputs(    scheduler_output, batch_req_state)block_tables, slot_mappings = self.prepare_attn(input_batch)
```

其中 `prepare_inputs()` 执行两个重要操作：

```
prepare_prefill_inputs(...)  # 当 batch 包含 prefill 时prepare_pos_seq_lens(...)
```

然后调用：

```
def prepare_attn(self, input_batch):    block_tables = self.block_tables.gather_block_tables(        input_batch.idx_mapping,        num_reqs_padded=input_batch.num_reqs_after_padding,        num_computed_tokens=self.req_states.num_computed_tokens,    )    slot_mappings = self.block_tables.compute_slot_mappings(        input_batch.idx_mapping,        input_batch.query_start_loc,        input_batch.positions,        num_tokens_padded=input_batch.num_tokens_after_padding,    )    return block_tables, slot_mappings
```

这里就是上层 Scheduler 和底层 KV Cache 写入之间的桥梁。

### `slot_mapping`**&#x20;是怎么计算的？**

继续进入：

[CPUBlockTables.compute_slot_mappings()](https://github.com/kleeeeea/vllm_fork/blob/58142d63dd7c913ca852af1593d0deb606124a3d/vllm/v1/worker/cpu/block_table.py?utm_source=chatgpt.com#L157-L179)

核心是：

```
ops.compute_slot_mapping_cpu(    self.block_tables[group_id],    slot_mappings[group_id],    idx_mapping,    query_start_loc,    positions,    self.block_sizes[group_id],    self._slot_mapping_enabled[group_id],    PAD_SLOT_ID,)
```

这个函数得到：

- 每个 Request 对应的物理 Block Table。
- 当前 token 的绝对 Position。
- Block Size。
- 每个 token 对应的线性 KV Cache Slot。

逻辑上相当于：

```
logical_block_idx = position // block_sizephysical_block_idx = block_table[logical_block_idx]offset = position % block_sizeslot_id = physical_block_idx * block_size + offset
```

在你的例子中：

**Prefill：**

```
positions = [0, 1, 2, 3, 4]block_table = [[1]]block_size = 128slot_mapping = [128, 129, 130, 131, 132]
```

**Decode 下一轮：**

```
positions = [5]block_table = [[1]]block_size = 128slot_mapping = [133]
```

这些是正常无重映射情况下的推导值，实际仍以断点打印为准。

## **5. 最底层：C++ 写入函数怎么处理 Prefill 和 Decode？**

在 `CPUAttentionBackendImpl.do_kv_cache_update()` 中：

```
ops.cpu_attn_reshape_and_cache(    key,    value,    key_cache,    value_cache,    slot_mapping,    layer.isa,    ...)
```

C++ 对应：

[csrc/cpu/cpu_attn.cpp — cpu_attn_reshape_and_cache()](https://github.com/kleeeeea/vllm_fork/blob/58142d63dd7c913ca852af1593d0deb606124a3d/csrc/cpu/cpu_attn.cpp?utm_source=chatgpt.com)

这里读取：

```
const int64_t token_num = key.size(0);
const int64_t head_num = key.size(1);
const int64_t head_dim = key.size(2);
```

然后：

```
attn_impl::reshape_and_cache(
    key.data_ptr<scalar_t>(),
    value.data_ptr<scalar_t>(),
    reinterpret_cast<kv_t*>(key_cache.data_ptr()),
    reinterpret_cast<kv_t*>(value_cache.data_ptr()),
    slot_mapping.data_ptr<int64_t>(),
    token_num,
    // 后面还有 strides 和其他参数
);
```

**真正控制写入行为的两个参数是：**

1. `token_num`：本轮需要写多少个 token。
2. `slot_mapping`：每个 token 写到哪个物理位置。

对于你的 Prefill，逻辑上执行：

```
for i in range(5):    slot = slot_mapping[i]    write_kv(slot, key[i], value[i])
```

对于 Decode：

```
for i in range(1):    slot = slot_mapping[i]    write_kv(slot, key[i], value[i])
```

这是底层的简化伪代码，不代表具体 CPU ISA 实现一定以相同循环方式执行。实际写入可能进行向量化、数据布局转换及量化。

**因此，这两个阶段没有本质不同的 KV 写入语义，都是把本轮新计算出来的 K/V 写入指定槽位。**

真正不同的是读取：

- Prefill 通常有多个 Query，同时需要 Causal Mask。
- Decode 通常每请求一个 Query，需要访问全部允许关注的历史 K/V。

这个区别由 `query_start_loc`、`seq_lens`、`block_table`、`causal` 和 CPU 的 `scheduler_metadata` 等参数共同驱动，而不是由 KV 写入函数单独决定。

## **6. 对应你当前 Stacktrace，每个关键参数在哪里产生？**

| 层级              | 函数                              | 关键数据                                                 |
| --------------- | ------------------------------- | ---------------------------------------------------- |
| EngineCore      | `step()`                        | 调用 Scheduler                                         |
| Scheduler       | `schedule()`                    | `num_scheduled_tokens`、KV Block 分配                   |
| CPU ModelRunner | `prepare_inputs()`              | `input_ids`、`positions`、`query_start_loc`、`seq_lens` |
| CPU ModelRunner | `prepare_attn()`                | `block_table`、`slot_mapping`                         |
| Forward Context | `set_forward_context()`         | 将 Metadata 和 Slot Mapping 传给 Attention 层             |
| Qwen2           | `Qwen2Attention.forward()`      | 本轮 `query`、`key`、`value`                             |
| vLLM Attention  | `unified_kv_cache_update()`     | 获取当前层的 `layer_slot_mapping`                          |
| CPU Backend     | `do_kv_cache_update()`          | 写入 KV Cache                                          |
| C++             | `cpu_attn_reshape_and_cache()`  | 按 `token_num`、`slot_mapping` 执行实际写入                  |
| C++             | `cpu_attention_with_kv_cache()` | 按 `seq_lens`、`block_table` 读取并计算                     |

这里有一个非常关键的设计：

**Scheduler 不需要知道每个 Query Head 如何计算 Attention，C++ Kernel 也不需要知道一个 Request 正在 Prefill 还是 Decode。**

两者通过中间的 token 数量、positions、block table 和 slot mapping 衔接。

## **7. 我建议你如何用 Pdb 追踪这两轮？**

因为你已经能单步执行整个 Python 调用栈，最好的办法是分别在 Scheduler、ModelRunner、KV Update 三处设断点。

先回到 Pdb，执行：

```
(Pdb++) b vllm/v1/engine/core.py:720(Pdb++) b vllm/v1/worker/cpu/standalone_model_runner.py:1059(Pdb++) b vllm/v1/attention/backends/cpu_attn.py:481
```

其中行号以实际文件为准，第三处更稳妥的是在 `do_kv_cache_update()` 内的 `ops.cpu_attn_reshape_and_cache(...)` 那一行设置断点。

到达 `EngineCore.step()` 时：

```
p scheduler_output.num_scheduled_tokensp scheduler_output.total_num_scheduled_tokens
```

到达 ModelRunner 的 `prepare_attn()` 之后：

```
p input_batch.positionsp input_batch.query_start_locp input_batch.seq_lensp block_tablesp slot_mappings
```

到达 `do_kv_cache_update()` 内：

```
p key.shapep value.shapep slot_mappingp kv_cache.shape
```

预计在你的单请求例子中看到：

| 检查点               | Prefill                 | 下一轮 Decode |
| ----------------- | ----------------------- | ---------- |
| Scheduled tokens  | 5                       | 1          |
| `positions`       | `[0,1,2,3,4]`           | `[5]`      |
| `query_start_loc` | `[0,5]`                 | `[0,1]`    |
| `seq_lens`        | `[5]`                   | `[6]`      |
| `slot_mapping`    | `[128,129,130,131,132]` | `[133]`    |
| `key.shape`       | `[5,2,64]`              | `[1,2,64]` |
| `block_table`     | `[[1]]`                 | `[[1]]`    |

前提是正常的单请求、自回归解码、没有 Prefix Cache 重用或其他特殊调度情况。

### **还有一个容易忽视的细节**

你的第一轮 Prefill 在写入 5 个 token 的 KV 后，会利用最后一个 token 的 Hidden State 做 Sampling，产生第一个新 token。

**这个新生成的 token 此时还没有自己的 KV Cache。**

要到下一轮 `EngineCore.step()`，它作为输入再次经过 Qwen2 Forward，才会产生自己的 Key/Value，并被写入 Slot 133。

这也解释了为什么：

- 第一轮 `seq_lens=5`
- 第一轮结束已经生成了第六个 token
- 第二轮计算时才写入第六个 token 的 KV

## **8. 还有两种重要的特殊情况**

**Chunked Prefill**

如果 Prompt 有 300 个 token，但每轮最多调度 128 个，那么可能出现：

```
Step 1: positions 0–127    → 写入 128 个 KV
Step 2: positions 128–255  → 写入 128 个 KV
Step 3: positions 256–299  → 写入 44 个 KV
```

虽然这三轮属于 Prefill，但底层仍然调用同一个 KV 写入算子。

**Prefix Cache Hit**

假设前 128 个 token 的 KV 已经存在，Scheduler 可以复用它们，仅调度剩下的部分。此时 ModelRunner 的 `positions` 从尚未计算的位置开始，底层不会重新写入所有历史 Key/Value。

因此准确地说，**Prefill 不等于一定从 Position 0 开始，也不等于一定写入整个 Prompt。**

最终你可以把这套设计记成三个公式：

调度多少 token：

\\[ N\_{\text{scheduled}}\approx N\_{\text{known}}-N\_{\text{computed}} \\]

写入哪个槽位：

\\[ \text{slot}=\text{block\\\_table}\left[\left\lfloor\frac{position}{B}\right\rfloor\right]\times B+(position\bmod B) \\]

然后在 C++ 中：

\\[ KVCache[\text{slot}]\leftarrow(K\_{\text{new}},V\_{\text{new}}) \\]

其中第一个公式是普通无特殊调度情况下的简化表达。

**结论：最值得你继续单步研究的是&#x20;**`StandaloneCPUModelRunner.prepare_attn()`**，特别是&#x20;**`compute_slot_mapping_cpu()`**。它正是把 Scheduler 的 Token 调度决策转换成 C++ KV Cache 写入地址的关键环节。**
