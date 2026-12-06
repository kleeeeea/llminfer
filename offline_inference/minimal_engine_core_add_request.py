"""最小可运行的 EngineCore.add_request() 示例。

再往下一层，绕过 LLM、LLMEngine 和 EngineCoreClient (InprocClient)，直接构造:
    engine_core = EngineCore(vllm_config, executor_class, collect_stats=False)
把 EngineCoreRequest 转成调度器 Request 后，直接调用:
    engine_core.add_request(req, request_wave)
再循环调用 engine_core.step() 直到生成完成。
"""

import time

from vllm import SamplingParams
from vllm.engine.arg_utils import EngineArgs
from vllm.sampling_params import RequestOutputKind
from vllm.tokenizers import get_tokenizer
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.core import EngineCore
from vllm.v1.executor.abstract import Executor


def main():
    vllm_config = EngineArgs(
        model="Qwen/Qwen2.5-0.5B-Instruct",
        dtype="float32",
        max_model_len=128,
        enforce_eager=True,
    ).create_engine_config()

    executor_class = Executor.get_class(vllm_config)
    engine_core = EngineCore(
        vllm_config=vllm_config,
        executor_class=executor_class,
        collect_stats=False,
    )

    sampling_params = SamplingParams(
        temperature=0.8,
        top_p=0.95,
        max_tokens=16,
        stop_token_ids=[151643],
        output_kind=RequestOutputKind.FINAL_ONLY,
    )
    engine_core_request = EngineCoreRequest(
        request_id="0",
        prompt_token_ids=[9707, 11, 847, 829, 374],  # "Hello, my name is"
        prompt_embeds=None,
        prompt_is_token_ids=None,
        mm_features=None,
        sampling_params=sampling_params,
        pooling_params=None,
        arrival_time=time.time(),
        lora_request=None,
        cache_salt=None,
        priority=0,
        data_parallel_rank=None,
        trace_headers=None,
        resumable=False,
        session_id=None,
        kv_hints=None,
    )

    try:
        # 1. EngineCoreRequest -> vllm.v1.request.Request (带 block_hasher 与可变调度状态)
        req, request_wave = engine_core.preprocess_add_request(engine_core_request)
        print(f"Scheduler Request: type={type(req)}, id={req.request_id!r}, status={req.status}")

        # 2. 核心调用: core.py:568 -> EngineCore.add_request() -> Scheduler.add_request()
        engine_core.add_request(req, request_wave)

        # 3. 逐 step 驱动 EngineCore.step() (Schedule -> execute_model -> sample_tokens -> update_from_output)
        generated_token_ids: list[int] = []
        finish_reason = None
        step_num = 0
        while True:
            step_num += 1
            outputs, model_executed = engine_core.step_fn()
            engine_core.post_step(model_executed=model_executed)
            client_outputs = outputs.get(0) if outputs else None
            done = False
            if client_outputs is not None:
                for out in client_outputs.outputs:
                    generated_token_ids.extend(out.new_token_ids)
                    if out.finished:
                        finish_reason = out.finish_reason
                        done = True
            if done:
                break

        tokenizer = get_tokenizer(vllm_config.model_config.tokenizer)
        text = tokenizer.decode(generated_token_ids, skip_special_tokens=True)

        print("\nGenerated Outputs (via EngineCore):\n" + "-" * 60)
        print(f"Steps:         {step_num}")
        print(f"RequestID:     {req.request_id}")
        print(f"FinishReason:  {finish_reason}")
        print(f"TokenIDs:      {generated_token_ids}")
        print(f"DecodedText:   {text!r}")
        print("-" * 60)
    finally:
        engine_core.shutdown()


if __name__ == "__main__":
    main()
