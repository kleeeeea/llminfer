"""最小可运行的 InputProcessor.process_inputs() 示例 (不加载模型权重、不跑推理)。

直接构造 VllmConfig + InputProcessor，按你 PDB 栈里的真实参数调用:
    request = input_processor.process_inputs(...)
命中 vllm/v1/engine/input_processor.py:592 返回 EngineCoreRequest，并打印其关键属性。
"""

import time

from vllm import SamplingParams
from vllm.engine.arg_utils import EngineArgs
from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine.input_processor import InputProcessor


def main():
    # 只解析模型配置与 tokenizer，不加载任何模型权重
    vllm_config = EngineArgs(
        model="Qwen/Qwen2.5-0.5B-Instruct",
        dtype="float32",
        max_model_len=128,
        enforce_eager=True,
    ).create_engine_config()
    input_processor = InputProcessor(vllm_config)

    now = time.time()
    request_id = "0"
    prompt = {
        "type": "token",
        "prompt_token_ids": [9707, 11, 847, 829, 374],
        "prompt": "Hello, my name is",
        "arrival_time": now,
    }
    params = SamplingParams(
        temperature=0.8,
        top_p=0.95,
        max_tokens=16,
        output_kind=RequestOutputKind.FINAL_ONLY,
    )

    # 核心调用: 命中 input_processor.py:592 -> return EngineCoreRequest(...)
    request = input_processor.process_inputs(
        request_id=request_id,
        prompt=prompt,
        params=params,
        supported_tasks=("generate",),
        arrival_time=now,
        lora_request=None,
        tokenization_kwargs=None,
        trace_headers=None,
        priority=0,
        data_parallel_rank=None,
        resumable=False,
        session_id=None,
        kv_hints=None,
    )

    print("\nEngineCoreRequest 属性:\n" + "-" * 60)
    print(f"type:                {type(request)}")
    for attr in (
        "request_id",
        "prompt_token_ids",
        "prompt_embeds",
        "prompt_is_token_ids",
        "mm_features",
        "sampling_params",
        "pooling_params",
        "arrival_time",
        "lora_request",
        "cache_salt",
        "priority",
        "data_parallel_rank",
        "trace_headers",
        "resumable",
        "session_id",
        "kv_hints",
    ):
        print(f"{attr:20s} = {getattr(request, attr)!r}")
    print("-" * 60)


if __name__ == "__main__":
    main()
