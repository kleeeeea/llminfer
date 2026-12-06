"""最小可运行的 LLMEngine.add_request() 示例。

绕过上层 LLM 封装，直接按你 PDB 栈中看到的真实参数调用:
    engine.add_request(request_id="0", prompt=..., params=..., priority=0)
命中 vllm/v1/engine/llm_engine.py:275 的 `self.input_processor.process_inputs(...)` 分支，
然后通过 `while engine.has_unfinished_requests(): engine.step()` 跑完生成。
"""

import time

from vllm import SamplingParams
from vllm.engine.arg_utils import EngineArgs
from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine.llm_engine import LLMEngine


def main():
    engine_args = EngineArgs(
        model="Qwen/Qwen2.5-0.5B-Instruct",
        dtype="float32",
        max_model_len=128,
        enforce_eager=True,
    )
    engine = LLMEngine.from_engine_args(engine_args)

    # 与你 PDB 中 `a` 打印出来的参数保持一致 (已经 tokenized 的 EngineInput 字典)
    request_id = "0"
    prompt = {
        "type": "token",
        "prompt_token_ids": [9707, 11, 847, 829, 374],
        "prompt": "Hello, my name is",
        "arrival_time": time.time(),
    }
    params = SamplingParams(
        temperature=0.8,
        top_p=0.95,
        max_tokens=16,
        output_kind=RequestOutputKind.FINAL_ONLY,
    )

    # 核心调用: 命中 llm_engine.py:275 -> InputProcessor.process_inputs()
    #           -> OutputProcessor.add_request() -> InprocClient.add_request()
    engine.add_request(
        request_id=request_id,
        prompt=prompt,
        params=params,
        priority=0,
    )

    # 驱动 Scheduler + ModelRunner 逐 step 消费 Request 直到完成
    final_outputs = []
    while engine.has_unfinished_requests():
        step_outputs = engine.step()
        for out in step_outputs:
            if out.finished:
                final_outputs.append(out)

    print("\nGenerated Outputs:\n" + "-" * 60)
    for out in final_outputs:
        print(f"RequestID: {out.request_id}")
        print(f"Prompt:    {out.prompt!r}")
        print(f"Output:    {out.outputs[0].text!r}")
        print(f"TokenIDs:  {list(out.outputs[0].token_ids)}")
        print("-" * 60)


if __name__ == "__main__":
    main()
