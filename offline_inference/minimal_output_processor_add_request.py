"""最小可运行的 OutputProcessor.add_request() + process_outputs() 示例。

完全不加载模型权重、不调用 LLM forward，只需 tokenizer 即可独立验证 OutputProcessor 完整生命周期:
  1. output_processor.add_request(req, prompt) -> 创建 RequestState 注册到 self.request_states
  2. process_outputs([中间 EngineCoreOutput])  -> 增量 detokenize (FINAL_ONLY 暂不产出 RequestOutput)
  3. process_outputs([结束 EngineCoreOutput])  -> 产出最终 RequestOutput 并销毁 self.request_states["0"]
"""

import time

from vllm import SamplingParams
from vllm.sampling_params import RequestOutputKind
from vllm.tokenizers import get_tokenizer
from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest, FinishReason
from vllm.v1.engine.output_processor import OutputProcessor


def main():
    tokenizer = get_tokenizer("Qwen/Qwen2.5-0.5B-Instruct")
    output_processor = OutputProcessor(
        tokenizer=tokenizer,
        collect_stats=False,
        stream_interval=1,
        tracing_enabled=False,
    )

    prompt_text = "Hello, my name is"
    sampling_params = SamplingParams(
        temperature=0.8,
        top_p=0.95,
        max_tokens=16,
        stop_token_ids=[151643],
        output_kind=RequestOutputKind.FINAL_ONLY,
    )
    request = EngineCoreRequest(
        request_id="0",
        external_req_id="0",
        prompt_token_ids=[9707, 11, 847, 829, 374],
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

    # 1. OutputProcessor.add_request() -> output_processor.py:713 (RequestState.from_new_request)
    output_processor.add_request(request, prompt_text, None, 0)
    req_state = output_processor.request_states["0"]
    print("[1] After output_processor.add_request(request, prompt_text, None, 0):")
    print(f"    request_states keys = {list(output_processor.request_states.keys())}")
    print(f"    req_state type      = {type(req_state)}")
    print(f"    req_state.prompt    = {req_state.prompt!r}")
    assert "0" in output_processor.request_states

    # 2. 喂入中间步骤的 EngineCoreOutput (使用前几次真实运行生成的前 3 个 token)
    # https://github.com/kleeeeea/vllm_fork/blob/58142d63dd7c913ca852af1593d0deb606124a3d/vllm/v1/engine/llm_engine.py?utm_source=chatgpt.com#L337-L363
    mid_res = output_processor.process_outputs(
        [
            EngineCoreOutput(
                request_id="0",
                new_token_ids=[8515, 323, 358],  # " Alex and I"
                finish_reason=None,
            )
        ]
    )
    print("\n[2] After intermediate process_outputs(new_token_ids=[8515, 323, 358]):")
    print(f"    request_outputs     = {mid_res.request_outputs} (FINAL_ONLY 暂不返回)")
    print(f"    detokenizer text    = {req_state.detokenizer.output_text!r}")
    print(f"    request_states keys = {list(output_processor.request_states.keys())}")
    assert mid_res.request_outputs == []
    assert "0" in output_processor.request_states

    # 3. 喂入结束步骤的 EngineCoreOutput (剩余 13 个 token + FinishReason.LENGTH)
    final_res = output_processor.process_outputs(
        [
            EngineCoreOutput(
                request_id="0",
                new_token_ids=[
                    614, 902, 4522, 1128, 311, 653, 448, 7037, 13, 358, 614, 902, 2734,
                ],
                finish_reason=FinishReason.LENGTH,
            )
        ]
    )
    req_out = final_res.request_outputs[0]
    print("\n[3] After final process_outputs(finish_reason=FinishReason.LENGTH):")
    print(f"    RequestOutput type  = {type(req_out)}")
    print(f"    request_id          = {req_out.request_id!r}")
    print(f"    finished            = {req_out.finished}")
    print(f"    finish_reason       = {req_out.outputs[0].finish_reason!r}")
    print(f"    output text         = {req_out.outputs[0].text!r}")
    print(f"    request_states keys = {list(output_processor.request_states.keys())} (已自动销毁)")
    assert req_out.finished is True
    assert len(output_processor.request_states) == 0

    print("\n==> OutputProcessor 独立验证全部通过 ✅")


if __name__ == "__main__":
    main()
