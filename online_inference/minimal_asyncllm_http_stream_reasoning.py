"""最小可运行的 AsyncLLM 流式 Reasoning (思考过程) 示例 (Qwen3 + vLLM qwen3 ReasoningParser)。

使用进程内 ASGI (httpx.ASGITransport -> FastAPI StreamingResponse -> AsyncLLM),
展示流式推理时如何把模型输出实时拆分为 `reasoning` delta 和 `content` delta:
  1. 用 Qwen3 chat template (enable_thinking=True) 渲染对话 prompt
  2. SamplingParams.output_kind = RequestOutputKind.DELTA, skip_special_tokens = False
     (保留 <think> / </think> 标签供 ReasoningParser 解析)
  3. 每步调用 vLLM 内置 `ReasoningParserManager.get_reasoning_parser("qwen3")` 的
     `extract_reasoning_streaming(...)` 拆出 `delta.reasoning` 和 `delta.content`
  4. 按 OpenAI chat.completion.chunk SSE 格式逐块推送并在客户端分别拼接展示 Reasoning 与 Content
"""

import asyncio
import json
import os
import time
import uuid

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
import httpx
from pydantic import BaseModel

from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.reasoning import ReasoningParserManager
from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine.async_llm import AsyncLLM

MODEL_NAME = os.environ.get("MODEL", "Qwen/Qwen3-0.6B")

engine: AsyncLLM | None = None
app = FastAPI()


class ChatCompletionReq(BaseModel):
    model: str = MODEL_NAME
    messages: list[dict[str, str]]
    max_tokens: int = 256
    temperature: float = 0.6
    top_p: float = 0.95
    stream: bool = True


@app.post("/v1/chat/completions")
async def create_chat_completion(req: ChatCompletionReq):
    assert engine is not None
    request_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"
    created = int(time.time())

    # 1. 用 Qwen3 tokenizer 的 chat template 渲染 (开启 thinking 模式, 引导模型输出 <think>...</think>)
    tokenizer = engine.renderer.tokenizer
    prompt_token_ids = tokenizer.apply_chat_template(
        req.messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    if not isinstance(prompt_token_ids, list):
        prompt_token_ids = list(prompt_token_ids["input_ids"])
    engine_input = {
        "type": "token",
        "prompt_token_ids": prompt_token_ids,
    }

    # 2. skip_special_tokens=False 保留 <think> / </think>, 交给 vLLM 的 qwen3 ReasoningParser 拆分
    sampling_params = SamplingParams(
        temperature=req.temperature,
        top_p=req.top_p,
        max_tokens=req.max_tokens,
        output_kind=RequestOutputKind.DELTA,
        skip_special_tokens=False,
    )

    reasoning_parser_cls = ReasoningParserManager.get_reasoning_parser("qwen3")
    reasoning_parser = reasoning_parser_cls(tokenizer)
    reasoning_parser.set_prompt_token_ids(prompt_token_ids)

    async def event_generator():
        previous_text = ""
        previous_token_ids: list[int] = []

        async for res in engine.generate(engine_input, sampling_params, request_id):
            choice = res.outputs[0]
            delta_text = choice.text
            delta_token_ids = list(choice.token_ids)
            current_text = previous_text + delta_text
            current_token_ids = previous_token_ids + delta_token_ids

            delta_msg = reasoning_parser.extract_reasoning_streaming(
                previous_text=previous_text,
                current_text=current_text,
                delta_text=delta_text,
                previous_token_ids=previous_token_ids,
                current_token_ids=current_token_ids,
                delta_token_ids=delta_token_ids,
            )

            previous_text = current_text
            previous_token_ids = current_token_ids

            delta_payload: dict[str, str] = {}
            if delta_msg is not None:
                if delta_msg.reasoning:
                    delta_payload["reasoning"] = delta_msg.reasoning
                if delta_msg.content:
                    delta_payload["content"] = delta_msg.content

            if delta_payload or choice.finish_reason is not None:
                chunk = {
                    "id": request_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req.model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": delta_payload,
                            "finish_reason": choice.finish_reason,
                        }
                    ],
                }
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

        yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


async def main():
    global engine
    engine_args = AsyncEngineArgs(
        model=MODEL_NAME,
        dtype="float32",
        max_model_len=384,
        max_num_seqs=1,
        enforce_eager=True,
    )
    engine = AsyncLLM.from_engine_args(engine_args)
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://local-asgi"
        ) as client:
            async with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": MODEL_NAME,
                    "messages": [
                        {
                            "role": "user",
                            "content": "What is 2 + 3? Think briefly and answer with just the number.",
                        }
                    ],
                    "max_tokens": 256,
                    "temperature": 0.6,
                    "top_p": 0.95,
                    "stream": True,
                },
            ) as resp:
                print(
                    f"\nHTTP Status: {resp.status_code}, Content-Type: {resp.headers.get('content-type')}"
                )
                print("SSE Stream Deltas (reasoning vs content):")
                reasoning_parts: list[str] = []
                content_parts: list[str] = []
                chunk_idx = 0
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    if line == "data: [DONE]":
                        print(f"  [{chunk_idx:02d}] {line}")
                        break
                    if line.startswith("data: "):
                        data = json.loads(line[len("data: ") :])
                        delta = data["choices"][0]["delta"]
                        finish = data["choices"][0]["finish_reason"]
                        if "reasoning" in delta:
                            reasoning_parts.append(delta["reasoning"])
                            print(f"  [{chunk_idx:02d}] [REASONING] {delta['reasoning']!r}")
                        if "content" in delta:
                            content_parts.append(delta["content"])
                            print(f"  [{chunk_idx:02d}] [CONTENT]   {delta['content']!r}")
                        if finish is not None:
                            print(f"  [{chunk_idx:02d}] [FINISH]    finish_reason={finish!r}")
                        chunk_idx += 1

                print("\n--- Reassembled Reasoning ---")
                print("".join(reasoning_parts))
                print("\n--- Reassembled Content ---")
                print("".join(content_parts))
    finally:
        engine.shutdown()
        engine = None


if __name__ == "__main__":
    asyncio.run(main())
