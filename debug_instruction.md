**能。即使使用&#x20;**`vllm serve`**&#x20;启动服务，你也可以逐层单步调试 Transformer 中每一个 MLP、Self Attention、RMSNorm 的&#x20;**`forward()`**&#x20;函数。**

多进程并不意味着不能单步调试，只意味着你需要将断点设置在执行模型推理的进程中，而不是仅仅在 HTTP Server 进程中。

另外，必须关闭 CUDA Graph 或其他可能绕过 Python `forward()` 的编译执行机制，优先使用 `--enforce-eager`。

## **1. 你可以单步调试到什么程度？**

以 Qwen2.5 为例，实际执行路径如下：

`vllm serve`

FastAPI → AsyncLLM → EngineCore

ModelRunner.execute_model()

Qwen2ForCausalLM.forward()

Qwen2Model.forward()

**Transformer Layer 0**

可设置断点

RMSNorm.forward()

SelfAttention.forward()

RMSNorm.forward()

MLP.forward()

Transformer Layer 1

⋮

Transformer Layer N-1

LM Head → Logits → Sampler

上述每一个 Python 模块都可以设置断点，并查看输入输出 Tensor。

## **2. 最简单的方案：直接使用远程 PDB**

甚至不需要 VS Code，也不需要关闭多进程。

首先安装：

```
uv pip install remote-pdb
```

打开 vLLM 源代码：

[vllm/model_executor/models/qwen2.py](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen2.py?utm_source=chatgpt.com)

找到 `Qwen2DecoderLayer` 的 `forward()` 方法，在第一行插入：

```
from remote_pdb import RemotePdbRemotePdb("127.0.0.1", 4444).set_trace()
```

这是因为普通 PDB 在子进程中可能无法正常读取终端输入，而 RemotePdb 通过 TCP 连接解决这个问题。vLLM 官方调试文档也介绍了子进程断点的相关问题。

[image](https://www.google.com/s2/favicons?domain=https://docs.vllm.ai\&sz=32)

vLLM



### **终端 1：启动 vLLM Server**

```
export VLLM_CPU_KVCACHE_SPACE=1

vllm serve Qwen/Qwen2.5-0.5B-Instruct \
    --dtype float32 \
    --max-model-len 128 \
    --max-num-seqs 1 \
    --tensor-parallel-size 1 \
    --enforce-eager
```

这里保留原始的多进程架构。

### **终端 2：连接调试器**

```
nc 127.0.0.1 4444
```

然后就可以使用 PDB 的命令：

```
(Pdb) l(Pdb) bt(Pdb) p hidden_states.shape(Pdb) p hidden_states.dtype(Pdb) p hidden_states.device(Pdb) n(Pdb) s
```

注意：vLLM 在启动时可能执行模型 profiling 或 warmup，所以模型 `forward()` 的断点可能在 HTTP Server 完成启动前就被触发。

### **终端 3：发送 HTTP 请求**

服务完成初始化后：

```
curl http://localhost:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "prompt": "Hello",
        "max_tokens": 2,
        "temperature": 0
    }'
```

## **3. Self Attention 和 MLP 的真实源代码**

在 `qwen2.py` 中，主要有以下几个类：

| Class               | 功能                   |
| ------------------- | -------------------- |
| `Qwen2ForCausalLM`  | 完整语言模型               |
| `Qwen2Model`        | Transformer 主体       |
| `Qwen2DecoderLayer` | 单个 Transformer Block |
| `Qwen2Attention`    | Self Attention       |
| `Qwen2MLP`          | Feed Forward Network |

这些都是 vLLM 自己实现的模型结构，并非简单地调用 Hugging Face Transformers 的整个模型。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub



例如，MLP 的计算逻辑可以简化为：

```
class Qwen2MLP(nn.Module):    def forward(self, x):        gate_up, _ = self.gate_up_proj(x)        x = self.act_fn(gate_up)        x, _ = self.down_proj(x)        return x
```

你可以逐行运行：

```
(Pdb) p x.shape(Pdb) n(Pdb) p gate_up.shape(Pdb) n(Pdb) p x.shape
```

Self Attention 同样可以追踪：

```
# 简化示意def forward(self, positions, hidden_states):    qkv, _ = self.qkv_proj(hidden_states)    q, k, v = qkv.split(...)    q, k = self.rotary_emb(positions, q, k)    attn_output = self.attn(q, k, v)    output, _ = self.o_proj(attn_output)    return output
```

可以观察 Q、K、V 的具体数值、shape、dtype，以及进入 Attention Backend 前后的结果。

## **4. 但是有一层边界**

Python 单步调试不能直接进入底层 C++ 机器指令。

| 计算过程                        | PDB 单步调试               |
| --------------------------- | ---------------------- |
| Transformer 层循环             | 可以                     |
| MLP.forward                 | 可以                     |
| Attention.forward           | 可以                     |
| QKV Projection              | 可以                     |
| RoPE Python 实现              | 可以                     |
| KV Cache Python 管理逻辑        | 可以                     |
| Attention Backend Python 代码 | 可以                     |
| PyTorch C++ 算子内部            | 需要 LLDB                |
| vLLM CPU C++ 算子内部           | 需要 LLDB                |
| CUDA Kernel 内部              | 需要 NVIDIA 环境及 CUDA 调试器 |

例如运行到：

```
y = torch.matmul(x, w)
```

PDB 可以查看 `x`、`w` 和 `y`，但无法逐行进入底层 C++ 矩阵乘法实现。

## **5. 针对你的 Mac M2，我建议的配置**

```
Mac M2 / 16GB
    vLLM 源码 CPU 编译
    Qwen2.5-0.5B-Instruct
    FP32
    Tensor Parallel = 1
    Max Model Len = 128
    Max Num Seqs = 1
    Enforce Eager = True
    RemotePdb
```

这样既保留了真实的 `vllm serve` 架构，又可以逐层调试模型推理。具体 CPU 算子兼容性仍取决于你编译的 vLLM 版本，这套完整配置尚未在你的 Mac 上实测。

**你不需要为了单步运行 Transformer 的每一个&#x20;**`forward()`**&#x20;而关闭多进程。只需要把调试器连接到真正执行模型&#x20;**`forward()`**&#x20;的子进程即可。**
