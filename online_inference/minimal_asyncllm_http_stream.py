"""最小可运行的 AsyncLLM 端到端 HTTP 流式示例 (streaming / SSE, 不起真实网络端口)。

与 minimal_asyncllm_http_nostream.py 的核心区别:
  1. SamplingParams.output_kind = RequestOutputKind.DELTA (每生成一步立刻 yield 增量文本, 不等 finished)
  2. FastAPI 返回 StreamingResponse(event_generator(), media_type="text/event-stream")
  3. 每个 chunk 按 OpenAI SSE 格式输出 `data: {...}\\n\\n`, 最后以 `data: [DONE]\\n\\n` 结束
  4. 客户端用 `async with client.stream("POST", ...)` + `resp.aiter_lines()` 实时逐块消费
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
from vllm.renderers.inputs.preprocess import parse_model_prompt
from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine.async_llm import AsyncLLM

MODEL_NAME = os.environ.get("MODEL", "Qwen/Qwen2.5-0.5B-Instruct")

engine: AsyncLLM | None = None
app = FastAPI()


class CompletionReq(BaseModel):
    model: str = MODEL_NAME
    prompt: str = "Hello, my name is"
    max_tokens: int = 16
    temperature: float = 0.8
    top_p: float = 0.95
    stream: bool = True


@app.post("/v1/completions")
async def create_completion(req: CompletionReq):
    assert engine is not None
    request_id = f"cmpl-{uuid.uuid4().hex[:8]}"
    created = int(time.time())

    # 1. 用 Renderer 把原始 prompt 渲染/tokenize 成 EngineInput
    parsed = parse_model_prompt(engine.model_config, req.prompt)
    tok_params = engine.renderer.default_cmpl_tok_params
    (engine_input,) = engine.renderer.render_cmpl([parsed], tok_params)

    # 2. streaming 关键: output_kind=DELTA, 每一步 decode 都会立刻产出本次新增的 delta 文本
    sampling_params = SamplingParams(
        temperature=req.temperature,
        top_p=req.top_p,
        max_tokens=req.max_tokens,
        output_kind=RequestOutputKind.DELTA,
    )

    async def event_generator():
        async for res in engine.generate(engine_input, sampling_params, request_id):
            choice = res.outputs[0]
            chunk = {
                "id": request_id,
                "object": "text_completion",
                "created": created,
                "model": req.model,
                "choices": [
                    {
                        "index": 0,
                        "text": choice.text,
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
        max_model_len=128,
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
                "/v1/completions",
                json={
                    "model": MODEL_NAME,
                    "prompt": "Hello, my name is",
                    "max_tokens": 16,
                    "temperature": 0.8,
                    "top_p": 0.95,
                    "stream": True,
                },
            ) as resp:
                print(
                    f"\nHTTP Status: {resp.status_code}, Content-Type: {resp.headers.get('content-type')}"
                )
                print("SSE Stream Chunks:")
                full_text = []
                chunk_idx = 0
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    print(f"  [{chunk_idx:02d}] {line}")
                    chunk_idx += 1
                    if line.startswith("data: ") and line != "data: [DONE]":
                        data = json.loads(line[len("data: ") :])
                        full_text.append(data["choices"][0]["text"])
                print("\nReassembled Text:")
                print(repr("".join(full_text)))
    finally:
        engine.shutdown()
        engine = None


if __name__ == "__main__":
    asyncio.run(main())
