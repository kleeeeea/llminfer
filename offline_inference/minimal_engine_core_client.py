"""最小可运行的 EngineCoreClient (InprocClient) 示例。

再往下一层，绕过 LLM 和 LLMEngine，直接构造:
    EngineCoreClient.make_client(multiprocess_mode=False, asyncio_mode=False, ...)
直接提交 EngineCoreRequest，并循环调用 client.get_output() 驱动 EngineCore.step() 直到生成结束。
"""

import time

from vllm import SamplingParams
from vllm.engine.arg_utils import EngineArgs
from vllm.sampling_params import RequestOutputKind
from vllm.tokenizers import get_tokenizer
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.core_client import EngineCoreClient
from vllm.v1.executor.abstract import Executor


def main():
    vllm_config = EngineArgs(
        model="Qwen/Qwen2.5-0.5B-Instruct",
        dtype="float32",
        max_model_len=128,
        enforce_eager=True,
    ).create_engine_config()

    executor_class = Executor.get_class(vllm_config)
    client = EngineCoreClient.make_client(
        multiprocess_mode=False,  # 返回 InprocClient (单进程直调 EngineCore)
        asyncio_mode=False,
        vllm_config=vllm_config,
        executor_class=executor_class,
        collect_stats=False,
    )
    print(f"EngineCoreClient type: {type(client)}")

    # 直接构造 EngineCoreRequest (与 minimal_input_processor.py 产出完全一致)
    sampling_params = SamplingParams(
        temperature=0.8,
        top_p=0.95,
        max_tokens=16,
        stop_token_ids=[151643],
        output_kind=RequestOutputKind.FINAL_ONLY,
    )
    request = EngineCoreRequest(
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
        # 1. 提交请求: core_client.py:442 -> EngineCore.preprocess_add_request -> Scheduler.add_request
        client.add_request(request)

        # 2. 逐 step 拉取输出: core_client.py:432 -> EngineCore.step()
        generated_token_ids: list[int] = []
        finish_reason = None
        step_num = 0
        while True:
            step_num += 1
            engine_core_outputs = client.get_output()
            done = False
            for out in engine_core_outputs.outputs:
                generated_token_ids.extend(out.new_token_ids)
                if out.finished:
                    finish_reason = out.finish_reason
                    done = True
            if done:
                break

        tokenizer = get_tokenizer(vllm_config.model_config.tokenizer)
        text = tokenizer.decode(generated_token_ids, skip_special_tokens=True)

        print("\nGenerated Outputs (via EngineCoreClient):\n" + "-" * 60)
        print(f"Steps:         {step_num}")
        print(f"RequestID:     {request.request_id}")
        print(f"FinishReason:  {finish_reason}")
        print(f"TokenIDs:      {generated_token_ids}")
        print(f"DecodedText:   {text!r}")
        print("-" * 60)
    finally:
        client.shutdown()


if __name__ == "__main__":
    main()
