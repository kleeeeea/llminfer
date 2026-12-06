在prefill阶段，它的返回值大概是什么样的？之后怎么被sampling消费的？它是在哪里把hidden state取了最后一个？然后这些行为跟decode阶段有什么差别？

---

# **vLLM Prefill 和 Decode：Hidden States 如何进入 Sampling？**

你这个问题的关键是：**Prefill 虽然会计算所有 Prompt Tokens 的 Hidden States，但生成下一个 Token 时，通常只需要最后一个 Token 的 Hidden State。**

而在普通 Decode 阶段，因为本轮只有一个新输入 Token，所以不需要再从多个 Hidden States 中选最后一个。

我查了你指定 commit 的源码，真正选择 Hidden State 的地方是：

[standalone_model_runner.py：sample()](https://github.com/kleeeeea/vllm_fork/blob/58142d63dd7c913ca852af1593d0deb606124a3d/vllm/v1/worker/cpu/standalone_model_runner.py?utm_source=chatgpt.com#L933-L958)

核心代码只有三行：

```
sample_hidden_states = hidden_states[input_batch.logits_indices]logits = self.model.compute_logits(sample_hidden_states)sampler_output = self.sampler(logits, input_batch)
```

这里的 `input_batch.logits_indices` 就是你想找的变量。

## **1. 用你当前的 5-token Prefill 举例**

你的模型已经确认：

- Prompt 有 5 个 Tokens。
- Query Heads = 14，Head Dim = 64。
- 模型 Hidden Size = 896（14 × 64）。

假设当前执行的就是完整 Prompt 的最后一个 Prefill Chunk。

Prefill 的 Hidden States 选择过程

Qwen2 完整 Forward

`hidden_states.shape = [5, 896]`

h0

[896]

—

h1

[896]

—

h2

[896]

—

h3

[896]

—

h4

[896]

`logits_indices = [4]`

`hidden_states[[4]]`

Shape: `[1, 896]`

**LM Head**

`[1, 896] → [1, vocab_size]`

**Sampler**

根据 SamplingParams 选择第一个生成 Token

注意，你在 Attention Kernel 看到的：

```
output.shape = [5, 14, 64]
```

是单层 Attention 的结果，不是完整模型的返回值。

完整模型还要经过 `o_proj`、残差连接、MLP、后续 Decoder Layers 以及最终归一化，才得到用于 LM Head 的 Hidden States。

## **2. 完整模型返回值到底是什么？**

你前面的调用栈：

```
[18] StandaloneCPUModelRunner.execute_model()
     model_output = self.model(**model_inputs)

[19–27] TransformersForCausalLM
         → Qwen2Model.forward()
```

看这个源码：

[transformers/base.py](https://github.com/kleeeeea/vllm_fork/blob/58142d63dd7c913ca852af1593d0deb606124a3d/vllm/model_executor/models/transformers/base.py?utm_source=chatgpt.com#L1039-L1071)

它执行：

```
outputs = self.model(    input_ids=input_ids,    inputs_embeds=inputs_embeds,    use_cache=False,    position_ids=positions,    return_dict=False,    **kwargs,)hidden_states = outputs[0][0, ...]return hidden_states
```

这里有两处需要注意。

**第一，**`use_cache=False`**&#x20;不代表 vLLM 没有使用 KV Cache。** 只是没有使用 Hugging Face Transformers 自己的 `past_key_values` 返回机制。KV Cache 由外面的 vLLM Attention Backend 管理。

**第二，**`outputs[0][0, ...]`**&#x20;不是取最后一个 Token。**

实际含义：

```
outputs[0]        # [1, 5, 896]  (Transformers 的 batch 维)outputs[0][0, :]  # [5, 896]     (去掉 batch 维)
```

所以这里依然保留全部 5 个 Token 的 Hidden States。

真正选择最后一个 Hidden State 是后面的 `sample()`。

## **3. 最后一个 Hidden State 到底在哪里被选出来？**

这一步实际上分成两层。

### **第一步：在&#x20;**`prepare_inputs()`**&#x20;中确定采样位置**

在 [standalone_model_runner.py](https://github.com/kleeeeea/vllm_fork/blob/58142d63dd7c913ca852af1593d0deb606124a3d/vllm/v1/worker/cpu/standalone_model_runner.py?utm_source=chatgpt.com#L815-L849) 中：

```
logits_indices = combine_sampled_and_draft_tokens(    self.input_buffers.input_ids,    idx_mapping,    self.req_states.last_sampled_tokens,    query_start_loc,    seq_lens,    self.req_states.prefill_len,    self.req_states.last_sampled_tokens[:, :0],    cu_num_logits,    num_reqs,    self.model_state.num_new_sampled_tokens_per_step,)
```

这个函数进一步调用：

```
ops.combine_sampled_and_draft_tokens_cpu(...)
```

所以 `logits_indices` 不是在 Forward 结束之后才计算的，而是在 **Forward 之前准备 InputBatch 时就已经确定**。

对于你这个完整 Prefill，正常情况下：

```
query_start_loc = [0, 5]logits_indices = [4]
```

### **第二步：在&#x20;**`sample()`**&#x20;中真正索引 Hidden States**

源码：

```
def sample(self, hidden_states, input_batch, grammar_output):    sample_hidden_states = hidden_states[input_batch.logits_indices]    logits = self.model.compute_logits(sample_hidden_states)    sampler_output = self.sampler(logits, input_batch)    return sampler_output, ...
```

因此：

```
hidden_states.shape# [5, 896]input_batch.logits_indices# tensor([4])sample_hidden_states.shape# [1, 896]
```

这里必须使用 `[4]`，而不是直接 `hidden_states[-1]`，因为 vLLM 同时处理多个请求时，每个请求都需要选择自己的采样位置。

例如两个请求：

```
query_start_loc = [0, 5, 8]
```

代表：

- Request A 有 5 个当前 tokens。
- Request B 有 3 个当前 tokens。

如果这两个请求都需要采样，采样位置是：

```
logits_indices = [4, 7]
```

于是：

```
sample_hidden_states = hidden_states[[4, 7]]# [2, 896]
```

这样一次就可以为两个请求分别计算下一个 token 的 logits。

对于 Chunked Prefill，如果一个 Chunk 还没到 Prompt 末尾，通常不会为它采样新 Token，所以不能简单地把每个 `query_start_loc` 的末尾位置都当作必须采样的位置。

## **4. Sampling 是在 Model Forward 内部，还是外部？**

在你这个 commit 的 CPU 路径中，二者明确分离。

[Model Forward 和 sample_tokens()](https://github.com/kleeeeea/vllm_fork/blob/58142d63dd7c913ca852af1593d0deb606124a3d/vllm/v1/worker/cpu/standalone_model_runner.py?utm_source=chatgpt.com#L1139-L1205)

```
# execute_model() 内部model_output = self.model(**model_inputs)hidden_states = model_outputself.execute_model_state = ExecuteModelState(    input_batch=input_batch,    hidden_states=hidden_states,    ...)return output_intermediate_tensors
```

普通单机最后一个 Pipeline Rank 下，`output_intermediate_tensors` 是 `None`。

这意味着：

`execute_model()`**&#x20;并没有把&#x20;**`[5,896]`**&#x20;的 Hidden States 直接返回给 EngineCore，而是暂存在&#x20;**`self.execute_model_state.hidden_states`**&#x20;中。**

接着 `EngineCore.step()`：

```
future = self.model_executor.execute_model(    scheduler_output, non_block=True)model_output = self._wait_for_output(future)if model_output is None:    model_output = self.model_executor.sample_tokens(grammar_output)
```

`sample_tokens()` 再取出之前保存的 Hidden States：

```
hidden_states = self.execute_model_state.hidden_statessampler_output, num_sampled, num_rejected = self.sample(    hidden_states, input_batch, grammar_output)
```

这解释了为什么你在原先 Stacktrace 的 `model(**model_inputs)` 内部找不到 Sampling：**它在整个 Model Forward 结束之后，由 EngineCore 继续调用。**

## **5. Prefill 和 Decode 对比：到底差在哪里？**

假设 Prompt Tokens 是：

```
A B C D E
```

Prefill 预测出 F，之后 Decode 再预测 G。

### **Prefill：处理 A B C D E，预测 F**

```
input_ids = [A, B, C, D, E]# 完整 Qwen2 Forwardhidden_states = model(input_ids)# [5, 896]logits_indices = [4]sample_hidden_states = hidden_states[[4]]# [1, 896]logits = compute_logits(sample_hidden_states)# [1, vocab_size]sampled_token = sampler(logits)# F
```

这时 KV Cache 保存 A、B、C、D、E 的 K/V，但 **尚未保存 F 的 K/V**。

### **Decode：处理 F，预测 G**

```
input_ids = [F]# Forward 会读取历史 A-E 的 KV Cache# 并写入 F 自己的 KVhidden_states = model(input_ids)# [1, 896]logits_indices = [0]sample_hidden_states = hidden_states[[0]]# [1, 896]logits = compute_logits(sample_hidden_states)# [1, vocab_size]sampled_token = sampler(logits)# G
```

此时 KV Cache 保存 A–F 的 K/V。

### **两个阶段的 Shape 对照**

| 变量                           | Prefill     | Decode      |
| ---------------------------- | ----------- | ----------- |
| `input_ids.shape`            | `[5]`       | `[1]`       |
| `query.shape`                | `[5,14,64]` | `[1,14,64]` |
| KV Cache 读取范围                | A–E         | A–F         |
| `hidden_states.shape`        | `[5,896]`   | `[1,896]`   |
| `logits_indices`             | `[4]`       | `[0]`       |
| `sample_hidden_states.shape` | `[1,896]`   | `[1,896]`   |
| `logits.shape`               | `[1,V]`     | `[1,V]`     |
| Sampler 输出                   | F           | G           |

这里 \\(V\\) 表示词表大小。

核心区别是：**Prefill 做 5 个 Token 的 Forward，但只用最后一个 Hidden State 预测下一个 Token；Decode 做 1 个 Token 的 Forward，也只用这个 Hidden State 预测下一个 Token。**

不过 Sampling 算法本身是一样的，仍然根据 `temperature`、`top_p`、`top_k` 等参数选择 Token。

## **6. 你可以直接用 Pdb 验证**

我建议你在 `StandaloneCPUModelRunner.sample()` 的下面这行打断点：

```
sample_hidden_states = hidden_states[input_batch.logits_indices]
```

然后执行：

```
(Pdb++) p hidden_states.shape(Pdb++) p input_batch.logits_indices(Pdb++) p input_batch.query_start_loc(Pdb++) p input_batch.positions
```

对于这次 5-token Prefill，预计看到：

```
hidden_states.shape# torch.Size([5, 896])input_batch.logits_indices# tensor([4])  # 类型和设备以实际运行为准input_batch.query_start_loc# tensor([0, 5])
```

接着：

```
(Pdb++) n(Pdb++) p sample_hidden_states.shape# torch.Size([1, 896])(Pdb++) n(Pdb++) p logits.shape# torch.Size([1, vocab_size])
```

继续执行到下一轮 Decode，再看相同变量：

```
hidden_states.shape# torch.Size([1, 896])input_batch.logits_indices# tensor([0])
```

### **最后给你一张完整的数据流图**

```
                 Prefill                  Decode
                    │                       │
Input tokens     [5 tokens]              [1 token]
                    │                       │
                    ▼                       ▼
              Qwen2 Forward           Qwen2 Forward
                    │                       │
              [5, 896]                 [1, 896]
                    │                       │
                    ▼                       ▼
             logits_indices           logits_indices
                  [4]                      [0]
                    │                       │
                    └──────────┬────────────┘
                               ▼
                      sample_hidden_states
                           [1, 896]
                               │
                               ▼
                         compute_logits
                           [1, V]
                               │
                               ▼
                             Sampler
                               │
                               ▼
                      1 个新 Token ID
                               │
                               ▼
                  Scheduler 更新请求状态
                               │
                               ▼
                       下一次 Engine Step
```

另外有一个细节值得你留意：在这份实现中，`sample()` 只为生成 Token 选择相应 Hidden States；如果请求了 `prompt_logprobs`，后面的 `sample_tokens()` 还会调用 `compute_prompt_logprobs()`，可能消费更多 Prompt 位置的 Hidden States。这与通常只取最后位置进行下一个 Token 采样是两条不同用途的路径。

**你接下来最值得看的两处源码是：**

- [combine_sampled_and_draft_tokens()](https://github.com/kleeeeea/vllm_fork/blob/58142d63dd7c913ca852af1593d0deb606124a3d/vllm/v1/worker/cpu/input_batch.py?utm_source=chatgpt.com#L252-L273)：谁决定 `logits_indices`。
- [sample()](https://github.com/kleeeeea/vllm_fork/blob/58142d63dd7c913ca852af1593d0deb606124a3d/vllm/v1/worker/cpu/standalone_model_runner.py?utm_source=chatgpt.com#L929-L958)：谁真正索引 Hidden States、计算 Logits 并执行 Sampling。

这两个地方合起来，就是 **vLLM 从 Transformer Forward 输出走到 Token 生成** 的关键路径。
