这个request究竟是个什么东西？它在哪里被生成的？又是在哪里被消费的？给我比较完整的stack trace。

---

这次我们把 `LLM.generate()` 中的两个阶段彻底拆开：

1. `_add_completion_requests()`**：创建 Request，并把它加入 vLLM 的 Scheduler。**
2. `_run_engine()`**：Scheduler 消费 Request，驱动模型计算、采样，并持续更新 Request，直到生成结束。**

我已经按照你指定的仓库 commit `58142d63dd7c913ca852af1593d0deb606124a3d` 检查了对应源码。

先说一个非常重要的结论：

**vLLM 里面不止一种 Request 对象。真正被 Scheduler 管理和消费的，是&#x20;**`vllm.v1.request.Request`**，而不是最开始创建的&#x20;**`EngineCoreRequest`**。**

## **一、先理解 Request 究竟是什么**

假设你的程序是：

```
from vllm import LLM, SamplingParamsllm = LLM(model="Qwen/Qwen2.5-0.5B-Instruct")prompts = [    "Hello",    "What is AI?",]sampling_params = SamplingParams(    temperature=0.8,    max_tokens=3,)outputs = llm.generate(    prompts,    sampling_params,)
```

对 vLLM 来说，一个 Request 代表的是**一项需要追踪整个生命周期的推理任务**，并不只是一个 prompt。

它除了包含 prompt，还要记录生成参数、已经生成多少 token、KV Cache 状态、调度状态，以及什么时候应该停止。

### **1. Request 的几个主要形态**

| 阶段                 | 数据结构                | 职责                   |
| ------------------ | ------------------- | -------------------- |
| 用户输入               | `PromptType`        | 原始字符串或其他输入           |
| 渲染后                | `EngineInput`       | Tokenized prompt 等数据 |
| 进入 EngineCore 前    | `EngineCoreRequest` | 可提交给引擎的完整请求          |
| Scheduler 内        | `Request`           | 可变的推理任务状态            |
| Scheduler → Worker | `SchedulerOutput`   | 本轮执行计划               |
| EngineCore → 前端    | `EngineCoreOutput`  | 本轮生成结果               |
| 返回给用户              | `RequestOutput`     | 最终文本、token IDs 等     |

注意：`SchedulerOutput` 和 `RequestOutput` 不是 `Request` 的同一个类，它们只是不同阶段用于传递数据的结构。

### **2. 完整的对象生命周期**

**用户输入：PromptType**

"Hello"

Renderer.render_cmpl()

**EngineInput**

prompt_token_ids=[...]

InputProcessor.process_inputs()

**EngineCoreRequest**

request_id, prompt_token_ids, sampling_params, priority, ...

EngineCore.preprocess_add_request()

**Request（Scheduler 真正管理的对象）**

status, num_computed_tokens, output_token_ids, max_tokens, ...

waiting

等待

running

计算中

finished

完成

Scheduler 更新并输出生成结果

**RequestOutput**

outputs[0].text = "..."

接下来按照实际代码走。

## **二、阶段一：\_add_completion_requests() 的完整调用栈**

你的原始调用：

```
outputs = llm.generate(prompts, sampling_params)
```

会进入下面这条链：

```
run_batch_offlineinference.py
└── main()
    └── LLM.generate()
        │   entrypoints/llm.py:497
        │
        └── LLM._run_completion()
            │   entrypoints/common/offline.py:337
            │
            └── LLM._add_completion_requests()
                │   offline.py:304
                │
                ├── prompt_to_seq()
                │
                ├── _params_to_seq()
                │
                ├── _lora_request_to_seq()
                │
                ├── _priority_to_seq()
                │
                └── _render_and_add_requests()
                    │   offline.py:539
                    │
                    ├── _preprocess_cmpl_one()
                    │   └── _preprocess_cmpl()
                    │       ├── parse_model_prompt()
                    │       └── renderer.render_cmpl()
                    │
                    └── _add_request()
                        │   offline.py:568
                        │
                        └── LLMEngine.add_request()
                            │   llm_engine.py:233
                            │
                            ├── InputProcessor.process_inputs()
                            │   └── EngineCoreRequest(...)
                            │
                            ├── InputProcessor.assign_request_id()
                            │
                            ├── OutputProcessor.add_request()
                            │   └── RequestState.from_new_request()
                            │
                            └── InprocClient.add_request()
                                │
                                ├── EngineCore.preprocess_add_request()
                                │   └── Request.from_engine_core_request()
                                │
                                └── EngineCore.add_request()
                                    └── Scheduler.add_request()
                                        ├── self.requests[request_id] = request
                                        └── self._enqueue_waiting_request(request)
```

其中 `InprocClient` 是你之前给出的 stacktrace 中实际使用的 Client 类型。

### **第一步：\_add_completion_requests()**

源码：[offline.py:304–335](https://github.com/kleeeeea/vllm_fork/blob/58142d63dd7c913ca852af1593d0deb606124a3d/vllm/entrypoints/common/offline.py?utm_source=chatgpt.com#L304-L335)

核心代码如下：

```
def _add_completion_requests(self, prompts, params, ...):    seq_prompts = prompt_to_seq(prompts)    seq_params = self._params_to_seq(        params, len(seq_prompts)    )    seq_lora_requests = self._lora_request_to_seq(        lora_request, len(seq_prompts)    )    seq_priority = self._priority_to_seq(        priority, len(seq_prompts)    )    return self._render_and_add_requests(        prompts=(            self._preprocess_cmpl_one(prompt, ...)            for prompt in seq_prompts        ),        params=seq_params,        lora_requests=seq_lora_requests,        priorities=seq_priority,    )
```

这一步还没有创建真正的 `Request`。

它只是把输入统一整理成列表。

例如：

```
prompts = ["Hello", "What is AI?"]sampling_params = SamplingParams(max_tokens=3)
```

执行后逻辑上等价于：

```
seq_prompts = [    "Hello",    "What is AI?",]seq_params = [    sampling_params,    sampling_params,]seq_priority = [0, 0]
```

这里的 `seq_params` 可以包含同一个 `SamplingParams` 对象的多个引用，后面 `InputProcessor` 会为每个请求 clone 参数。

还有一个细节：

```
prompts=(    self._preprocess_cmpl_one(prompt, ...)    for prompt in seq_prompts)
```

这里用的是 **generator expression**，因此并不会一次性把全部 prompt 都预处理完，而是在 `_render_and_add_requests()` 迭代时逐个执行。

### **第二步：\_preprocess_cmpl_one() —— 将字符串转成 EngineInput**

源码：[offline.py:147–158](https://github.com/kleeeeea/vllm_fork/blob/58142d63dd7c913ca852af1593d0deb606124a3d/vllm/entrypoints/common/offline.py?utm_source=chatgpt.com#L147-L158)

```
def _preprocess_cmpl_one(self, prompt, ...):    (engine_input,) = self._preprocess_cmpl(        [prompt],        ...    )    return engine_input
```

内部调用：

```
parsed_prompts = [    parse_model_prompt(model_config, prompt)    for prompt in prompts]return renderer.render_cmpl(    parsed_prompts,    tok_params,    prompt_extras=prompt_extras,)
```

对纯文本来说，这一步主要实现：

```
"Hello"
    ↓
解析输入类型
    ↓
Tokenizer
    ↓
EngineInput
    {
        "type": "tokens",
        "prompt_token_ids": [...]
    }
```

这个例子中的 token IDs 是示意；真实 ID 需要通过你加载的模型 tokenizer 检查。

`EngineInput`**&#x20;还不是一个 Scheduler Request**，它主要包含模型输入数据，而不包含完整的调度状态。

### **第三步：\_render_and_add_requests() —— 逐个添加请求**

源码：[offline.py:539–566](https://github.com/kleeeeea/vllm_fork/blob/58142d63dd7c913ca852af1593d0deb606124a3d/vllm/entrypoints/common/offline.py?utm_source=chatgpt.com#L539-L566)

```
def _render_and_add_requests(self, prompts, params, ...):    added_request_ids = []    try:        for i, prompt in enumerate(prompts):            request_id = self._add_request(                prompt,                params[i],                ...            )            added_request_ids.append(request_id)    except Exception as e:        if added_request_ids:            self.llm_engine.abort_request(                added_request_ids,                internal=True            )        raise e    return added_request_ids
```

对两个 prompt 来说：

```
i = 0
    prompt = EngineInput("Hello")
    ↓
    _add_request()
    ↓
    返回 request_id

i = 1
    prompt = EngineInput("What is AI?")
    ↓
    _add_request()
    ↓
    返回 request_id
```

这个函数的异常处理也很重要：如果第二个请求添加失败，它会撤销之前已经成功添加的请求，避免留下部分已入队任务。

### **第四步：\_add_request() —— 生成 request_id**

源码：[offline.py:568–587](https://github.com/kleeeeea/vllm_fork/blob/58142d63dd7c913ca852af1593d0deb606124a3d/vllm/entrypoints/common/offline.py?utm_source=chatgpt.com#L568-L587)

```
def _add_request(self, prompt, params, ...):    if isinstance(params, SamplingParams):        params.output_kind = RequestOutputKind.FINAL_ONLY    request_id = str(next(self.request_counter))    return self.llm_engine.add_request(        request_id,        prompt,        params,        ...    )
```

这里有两个动作：

**动作 A：设置 FINAL_ONLY。**

离线 `LLM.generate()` 默认只关心最终完成的输出，不需要每生成一个 token 就向用户返回一次文本。

**动作 B：生成请求 ID。**

例如：

```
request_id = "0"request_id = "1"
```

这只是外部请求 ID。后面 `InputProcessor.assign_request_id()` 默认还会生成带随机后缀的内部 ID，用于引擎内部唯一标识请求。

### **第五步：LLMEngine.add_request() —— 真正创建 EngineCoreRequest**

源码：[llm_engine.py:233–339](https://github.com/kleeeeea/vllm_fork/blob/58142d63dd7c913ca852af1593d0deb606124a3d/vllm/v1/engine/llm_engine.py?utm_source=chatgpt.com#L233-L339)

核心入口：

```
request = self.input_processor.process_inputs(    request_id,    prompt,    params,    supported_tasks=self.get_supported_tasks(),    ...)
```

这次调用真正创建了 `EngineCoreRequest`。

在：

[InputProcessor.process_inputs():394–592](https://github.com/kleeeeea/vllm_fork/blob/58142d63dd7c913ca852af1593d0deb606124a3d/vllm/v1/engine/input_processor.py?utm_source=chatgpt.com#L394-L592)

最后返回：

```
return EngineCoreRequest(    request_id=request_id,    prompt_token_ids=prompt_token_ids,    prompt_embeds=prompt_embeds,    prompt_is_token_ids=prompt_is_token_ids,    mm_features=mm_features,    sampling_params=sampling_params,    pooling_params=pooling_params,    arrival_time=arrival_time,    lora_request=lora_request,    cache_salt=decoder_input.get("cache_salt"),    priority=priority,    data_parallel_rank=data_parallel_rank,    trace_headers=trace_headers,    resumable=resumable,    session_id=session_id,    kv_hints=kv_hints,)
```

这是第一个重要的对象创建位置。

从代码可以看出，`EngineCoreRequest` 主要负责把推理所需的数据封装起来，而不是负责进行调度。

它已经包含：

- Prompt token IDs
- Sampling 参数
- 请求 ID
- 到达时间
- 优先级
- LoRA、multimodal 等可选数据

但它还没有像 Scheduler 的 Request 那样维护 `num_computed_tokens`、运行状态和输出 token 历史。

## **三、EngineCoreRequest 怎么变成 Scheduler Request？**

我们继续跟踪 `LLMEngine.add_request()`。

### **第六步：注册前端状态，并提交到 EngineCore**

`LLMEngine.add_request()` 中还有这几行：

```
self.input_processor.assign_request_id(request)req_id = request.request_idself.output_processor.add_request(    request,    prompt_text,    None,    0,)self.engine_core.add_request(request)
```

这里实际上分成两条路线。

**EngineCoreRequest**

同一个请求被送到两个不同组件

**OutputProcessor**

创建 RequestState

负责保存 prompt、detokenizer、输出文本与完成状态

**EngineCore**

创建 Request

负责计算 token、调度、KV Cache 与生成进度

每轮生成完成，通过 request_id 对应结果

为什么要保存两个状态？

因为两者关注的东西不同：

| OutputProcessor.RequestState | Scheduler.Request  |
| ---------------------------- | ------------------ |
| 负责文本输出                       | 负责模型执行             |
| Detokenization               | Token 调度           |
| 文本停止条件                       | Token 数量和 EOS 停止条件 |
| 保存用户可见输出                     | 保存模型生成 token       |
| 控制输出流和状态清理                   | 控制 KV Block 和运行状态  |

这样 vLLM 可以把模型计算逻辑与用户输出处理逻辑分离开。

另外，默认的 `assign_request_id()` 会将原来的外部 ID 保存为 `external_req_id`，并生成随机化内部 ID。因此在 Scheduler 里看到的 ID 通常不是简单的 `"0"`。

### **第七步：InprocClient.add_request()**

源码：[core_client.py:441–443](https://github.com/kleeeeea/vllm_fork/blob/58142d63dd7c913ca852af1593d0deb606124a3d/vllm/v1/engine/core_client.py?utm_source=chatgpt.com#L441-L443)

```
def add_request(self, request: EngineCoreRequest):    req, request_wave = (        self.engine_core.preprocess_add_request(request)    )    self.engine_core.add_request(        req,        request_wave    )
```

注意 `request` 和 `req`。

它们不是相同的 Python 对象，而且类型不同：

```
request: EngineCoreRequestreq: Request
```

其中 `req` 才是真正由 Scheduler 使用的 Request。

### **第八步：EngineCore.preprocess_add_request()**

源码：[core.py:1295–1333](https://github.com/kleeeeea/vllm_fork/blob/58142d63dd7c913ca852af1593d0deb606124a3d/vllm/v1/engine/core.py?utm_source=chatgpt.com#L1295-L1333)

关键代码：

```
frontend_hashes = frontend_block_hashes(    request,    self.prefix_hash_config)req = Request.from_engine_core_request(    request,    self.request_block_hasher,    frontend_hashes)if req.use_structured_output:    self.structured_output_manager.grammar_init(req)return req, request.current_wave
```

真正的转换位置是：

```
Request.from_engine_core_request(...)
```

它定义在：

[v1/request.py:260–287](https://github.com/kleeeeea/vllm_fork/blob/58142d63dd7c913ca852af1593d0deb606124a3d/vllm/v1/request.py?utm_source=chatgpt.com#L260-L287)

其核心实现就是：

```
@classmethoddef from_engine_core_request(cls, request, block_hasher, block_hashes=None):    return cls(        request_id=request.request_id,        prompt_token_ids=request.prompt_token_ids,        sampling_params=request.sampling_params,        pooling_params=request.pooling_params,        arrival_time=request.arrival_time,        priority=request.priority,        block_hasher=block_hasher,        block_hashes=block_hashes,        ...    )
```

### **第九步：Request.init() —— 初始化推理状态**

源码：[v1/request.py:64–258](https://github.com/kleeeeea/vllm_fork/blob/58142d63dd7c913ca852af1593d0deb606124a3d/vllm/v1/request.py?utm_source=chatgpt.com#L64-L258)

除了保存 prompt 和 sampling params，这个类还初始化了：

```
self.status = RequestStatus.WAITINGself._output_token_ids = []self.num_computed_tokens = 0self.spec_token_ids = []self.num_in_flight_tokens = 0self.num_preemptions = 0
```

以及：

```
self.max_tokens = sampling_params.max_tokens
```

假设简化成这样：

```
request = Request(    request_id="0-abc123",    prompt_token_ids=[101, 102, 103],    sampling_params=SamplingParams(max_tokens=3),    pooling_params=None,)
```

那么初始状态可以理解为：

```
request.status = WAITINGrequest.prompt_token_ids = [101, 102, 103]request.output_token_ids = []request.num_computed_tokens = 0request.max_tokens = 3
```

这就是 Scheduler 要管理的对象。

### **第十步：Scheduler.add_request() —— Request 正式入队**

源码：[scheduler.py:3203–3245](https://github.com/kleeeeea/vllm_fork/blob/58142d63dd7c913ca852af1593d0deb606124a3d/vllm/v1/core/sched/scheduler.py?utm_source=chatgpt.com#L3203-L3245)

普通新请求的主要逻辑：

```
def add_request(self, request: Request):    existing = self.requests.get(request.request_id)    if existing is None:        self._enqueue_waiting_request(request)        self.requests[request.request_id] = request
```

这个 Scheduler 有两个非常重要的数据结构：

```
self.requestsself.waiting
```

前者是按 ID 查找请求的字典，后者是等待被调度的请求队列；具体代码中还存在 KV transfer 等特殊等待队列。

**Scheduler.requests — Dict**

"0-abc123" → Request A

prompt=[101,102,103], status=WAITING

"1-def456" → Request B

prompt=[201,202,203,204,205], status=WAITING

**Scheduler.waiting — Queue**

**Request A**

**Request B**

示意：两个 Request 已注册，但还没有执行模型 forward。

**到这里&#x20;**`_add_completion_requests()`**&#x20;的工作就结束了。**

要特别注意：此时模型不一定已经计算任何 token。请求只是被创建、注册并放进 Scheduler。

## **四、阶段二：\_run_engine() 怎样消费 Request？**

这个阶段的调用栈可以分为两部分：**执行模型** 和 **处理结果**。

### **完整 stack trace：执行路径**

```
LLM._run_engine()
  offline.py:589
│
└── LLMEngine.step()
      llm_engine.py:337
    │
    └── InprocClient.get_output()
          core_client.py:431
        │
        └── EngineCore.step()
              core.py:710
            │
            ├── Scheduler.schedule()
            │     scheduler.py:735
            │   ├── 读取 self.running
            │   ├── 读取 self.waiting
            │   ├── 分配 KV Cache blocks
            │   ├── NewRequestData.from_request()
            │   └── SchedulerOutput(...)
            │
            ├── UniProcExecutor.execute_model()
            │   └── collective_rpc()
            │       └── run_method()
            │           └── WorkerWrapperBase.execute_model()
            │               └── CPUWorker.execute_model()
            │                   └── StandaloneCPUModelRunner.execute_model()
            │                       ├── add_requests()
            │                       ├── update_requests()
            │                       ├── prepare_inputs()
            │                       └── self.model(**model_inputs)
            │                           └── Transformer.forward()
            │
            ├── model_executor.sample_tokens()
            │   └── Worker.sample_tokens()
            │       └── ModelRunner.sample_tokens()
            │           └── self.sample()
            │               ├── model.compute_logits()
            │               └── self.sampler()
            │
            └── Scheduler.update_from_output()
                ├── 按 request_id 查找 Request
                ├── _update_request_with_output()
                ├── 检查终止条件
                ├── 释放完成请求的 KV Cache
                └── EngineCoreOutput(...)
```

### **完整 stack trace：返回用户路径**

```
Scheduler.update_from_output()
  └── EngineCore.step() 返回
      └── InprocClient.get_output() 返回
          └── LLMEngine.step()
              └── OutputProcessor.process_outputs()
                  ├── 查找 RequestState
                  ├── detokenizer.update()
                  ├── make_request_output()
                  │   └── RequestOutput
                  └── _finish_request()
              └── 返回 list[RequestOutput]
                  └── LLM._run_engine()
                      ├── 检查 output.finished
                      ├── outputs.append(output)
                      └── 如果还有请求，继续下一轮
```

下面来看真正消费 Request 的位置。

### **1. Scheduler.schedule() —— 第一次真正读取等待中的 Request**

源码：[scheduler.py:735](https://github.com/kleeeeea/vllm_fork/blob/58142d63dd7c913ca852af1593d0deb606124a3d/vllm/v1/core/sched/scheduler.py?utm_source=chatgpt.com#L735)

调度逻辑的基本结构是：

```
def schedule(self, throttle_prefills=False):    # 先调度已有的 running requests    while req_index < len(self.running):        request = self.running[req_index]        ...    # 再尝试调度 waiting requests    while True:        ...        request = request_queue.peek_request()        ...
```

它会根据请求状态、token budget、KV Cache 资源以及其他约束，决定当前可以执行多少 token。

例如：

```
Request A:    prompt_token_ids = [101, 102, 103]    num_computed_tokens = 0Request B:    prompt_token_ids = [201, 202, 203, 204, 205]    num_computed_tokens = 0
```

假设 token budget 足够：

```
num_scheduled_tokens = {    "0-abc123": 3,    "1-def456": 5,}
```

表示：

- A 本轮计算 3 个 token。
- B 本轮计算 5 个 token。

这里计算的是 token 数量，而不只是请求数量。

### **2. Scheduler 创建 SchedulerOutput**

源码：[scheduler.py:1716–1800](https://github.com/kleeeeea/vllm_fork/blob/58142d63dd7c913ca852af1593d0deb606124a3d/vllm/v1/core/sched/scheduler.py?utm_source=chatgpt.com#L1716-L1800)

这里发生了一次重要的数据转换：

```
new_reqs_data = [    NewRequestData.from_request(        req,        req_to_new_blocks[req.request_id].get_block_ids(),        req.prefill_token_ids,        uses_mrope=self.model_uses_mrope,    )    for req in scheduled_new_reqs]
```

之后构造：

```
scheduler_output = SchedulerOutput(    scheduled_new_reqs=new_reqs_data,    scheduled_cached_reqs=cached_reqs_data,    num_scheduled_tokens=num_scheduled_tokens,    total_num_scheduled_tokens=total_num_scheduled_tokens,    ...)
```

为什么不直接把完整 `Request` 传给 Worker？

因为 Worker 只需要本轮模型执行相关的数据，不需要知道完整的 Scheduler 队列状态和调度策略。

`SchedulerOutput` 就是 Scheduler 给 Worker 的执行指令。

### **3. ModelRunner 消费 SchedulerOutput**

你的上一份 stacktrace 中，这个位置是：

[standalone_model_runner.py:1151](https://github.com/kleeeeea/vllm_fork/blob/58142d63dd7c913ca852af1593d0deb606124a3d/vllm/v1/worker/cpu/standalone_model_runner.py?utm_source=chatgpt.com#L1151)

ModelRunner 收到 `SchedulerOutput` 后，会同步本地请求状态，准备 `input_ids`、`positions`、`attn_metadata`、`slot_mappings` 等数据，然后调用模型。

```
model_output = self.model(**model_inputs)
```

注意这里模型本身并没有接收完整的 Scheduler `Request` 对象。

真正传给模型的是 Tensor。

因此，可以把处理路径理解为：

```
Scheduler.Request
    ↓
SchedulerOutput
    ↓
ModelRunner 内部 InputBatch
    ↓
input_ids / positions / Attention Metadata
    ↓
Transformer.forward()
```

### **4. Scheduler.update_from_output() —— 更新同一个 Request**

源码：[scheduler.py:2397](https://github.com/kleeeeea/vllm_fork/blob/58142d63dd7c913ca852af1593d0deb606124a3d/vllm/v1/core/sched/scheduler.py?utm_source=chatgpt.com#L2397)

模型 forward 和 sampling 完成后，Scheduler 会处理新生成的 token。

关键代码：

```
for req_id, num_tokens_scheduled in num_scheduled_tokens.items():    request = self.requests.get(req_id)    ...    req_index = req_indices[req_id]    generated_token_ids = (        sampled_token_ids[req_index]        if sampled_token_ids else []    )    ...    if new_token_ids:        new_token_ids, stopped = (            self._update_request_with_output(                request,                new_token_ids,                is_stale=output_is_stale,            )        )
```

这里的：

```
request = self.requests.get(req_id)
```

找回的正是最早放入 Scheduler 的那个 Request 对象。

这也是 Request 生命周期中最关键的一点：**Request 不是每生成一个 token 就新建一次，而是同一个对象在多轮 step 中不断更新。**

例如普通生成场景：

| 时刻                    | `num_computed_tokens` | `output_token_ids` | 状态                     |
| --------------------- | --------------------- | ------------------ | ---------------------- |
| 创建                    | 0                     | `[]`               | WAITING                |
| Prefill + Sampling 完成 | 3                     | `[301]`            | RUNNING                |
| 第一次 Decode 完成         | 4                     | `[301,302]`        | RUNNING                |
| 第二次 Decode 完成         | 5                     | `[301,302,303]`    | FINISHED_LENGTH_CAPPED |

这里假设 prompt 长 3、每轮生成 1 个 token、`max_tokens=3`，没有 prefix cache、推测解码或特殊调度行为。

注意 `num_computed_tokens` 不等于 `prompt_len + output_len` 的每一轮实时值。采样出的最新 token 通常要到下一轮 forward 才被计入已计算 token 数。

当请求完成后，Scheduler 会释放相应的运行资源，并产生带有终止信息的 `EngineCoreOutput`。

## **五、Request 最终在哪里被销毁？**

Request 有两份状态，因此也有两处清理。

**Scheduler 侧**：

在 [Scheduler.update_from_output()](https://github.com/kleeeeea/vllm_fork/blob/58142d63dd7c913ca852af1593d0deb606124a3d/vllm/v1/core/sched/scheduler.py?utm_source=chatgpt.com#L2397) 中处理停止条件，正常完成的请求会经过 `_handle_stopped_request()` 和 `_free_request()` 等逻辑，释放 KV Cache 并从 Scheduler 的活跃请求管理中移除。

**OutputProcessor 侧**：

在 [output_processor.py:764–946](https://github.com/kleeeeea/vllm_fork/blob/58142d63dd7c913ca852af1593d0deb606124a3d/vllm/v1/engine/output_processor.py?utm_source=chatgpt.com#L764-L946)：

```
def process_outputs(self, engine_core_outputs, ...):    for engine_core_output in engine_core_outputs:        req_id = engine_core_output.request_id        req_state = self.request_states.get(req_id)        # 将 token IDs 解码为文本        stop_string = req_state.detokenizer.update(...)        # 构造用户可见的结果        request_output = req_state.make_request_output(...)        if request_output:            request_outputs.append(request_output)        # 已完成则清理        if finish_reason is not None:            self._finish_request(req_state)    return OutputProcessorOutput(        request_outputs=request_outputs,        reqs_to_abort=reqs_to_abort,    )
```

其中 `_finish_request()` 最关键的一行是：

```
self.request_states.pop(req_id)
```

这样前端保存的 RequestState 也被移除了。

最终 `_run_engine()` 收集完成的 `RequestOutput` 并返回。

## **六、如何用 Pdb 实际追踪 Request 的生命周期？**

我建议你不要直接追到模型 forward。这次先关注 Request 的产生和调度，选取下面 5 个断点。

**Pdb 断点命令**

&#x20;复制

```
b vllm/v1/engine/input_processor.py:581
b vllm/v1/engine/core.py:1323
b vllm/v1/core/sched/scheduler.py:3203
b vllm/v1/core/sched/scheduler.py:735
b vllm/v1/core/sched/scheduler.py:2397
c
```

断点行号以该 commit 为参考。执行前如有行号偏差，可以用 `l` 查看实际源码并调整。

### **断点 1：EngineCoreRequest 创建**

在 `InputProcessor.process_inputs()` 最后：

```
return EngineCoreRequest(...)
```

你可以检查：

```
p request_idp prompt_token_idsp sampling_paramsp type(engine_input)
```

这里还没有完整的 Scheduler Request。

### **断点 2：Request.from_engine_core_request()**

在 `EngineCore.preprocess_add_request()` 进入转换函数：

```
s
```

然后：

```
p type(req)p req.request_idp req.statusp req.num_computed_tokensp req.output_token_idsp req.max_tokens
```

这里你第一次看到了拥有完整调度状态的 `Request`。

### **断点 3：Scheduler.add_request()**

在 `Scheduler.add_request()`：

```
p request.request_idp request.statusp len(self.requests)p len(self.waiting)
```

然后单步执行，观察：

```
self._enqueue_waiting_request(request)self.requests[request.request_id] = request
```

再检查：

```
p list(self.requests.keys())p len(self.waiting)
```

### **断点 4：Scheduler.schedule()**

在 `Scheduler.schedule()`：

```
p len(self.waiting)p len(self.running)p list(self.requests.keys())
```

继续到构造 `SchedulerOutput` 的位置：

```
p num_scheduled_tokensp total_num_scheduled_tokensp new_reqs_data
```

这样就可以直接看到 Request 如何转化成调度计划。

### **断点 5：Scheduler.update_from_output()**

在采样结果返回以后：

```
p model_runner_output.sampled_token_idsp scheduler_output.num_scheduled_tokens
```

进入对请求逐个更新的循环后：

```
p req_idp request.statusp request.num_computed_tokensp list(request.output_token_ids)
```

下一轮再执行到这个断点，你就能看到同一个 Request 如何不断增加生成 token。

## **七、总结：最重要的两条链**

**创建与入队（执行一次）**

```
LLM.generate()
  → _add_completion_requests()
    → _render_and_add_requests()
      → _add_request()
        → LLMEngine.add_request()
          → InputProcessor.process_inputs()
            → EngineCoreRequest(...)
          → InprocClient.add_request()
            → EngineCore.preprocess_add_request()
              → Request.from_engine_core_request()
            → Scheduler.add_request()
              → waiting queue
```

**调度与生成（循环执行）**

```
_run_engine()
  → LLMEngine.step()
    → EngineCore.step()
      → Scheduler.schedule()
      → ModelRunner.execute_model()
      → ModelRunner.sample_tokens()
      → Scheduler.update_from_output()
    → OutputProcessor.process_outputs()
  → 下一轮 step() 或结束
```

这里所谓的完整 stack trace，是把多个实际调用栈连成生命周期调用树。**并不是某个 Pdb 时刻能用一次&#x20;**`w`**&#x20;同时看到所有函数**：因为创建请求的调用栈会在 `_run_engine()` 开始前返回，调度、模型计算和输出处理也会依次执行。

你可以将整个架构理解为：

- `EngineCoreRequest`：描述用户要求模型完成什么任务。
- `Request`：记录这项推理任务当前完成到哪一步。
- `SchedulerOutput`：描述本轮模型具体要计算什么。
- `RequestOutput`：向用户报告这项任务产生了什么结果。

真正贯穿整个生成过程、维护状态的核心对象，就是 `vllm.v1.request.Request`。它值得你重点阅读，尤其是 `num_computed_tokens`、`output_token_ids`、`status` 以及 KV Block 关联信息。
