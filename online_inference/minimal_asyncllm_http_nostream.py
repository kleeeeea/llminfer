"""最小可运行的 AsyncLLM 端到端 HTTP 流程示例 (non-streaming / stream=False, 不起真实网络端口)。

使用 httpx.ASGITransport 在进程内直接把 HTTP POST /v1/completions 发给 FastAPI app,
一键从 HTTP 请求跑通到 HTTP JSON 响应，方便单终端直接 pdb++ 单步调试:
  httpx POST /v1/completions (stream=False)
    -> FastAPI create_completion()       (解析 JSON + Renderer tokenize)
    -> AsyncLLM.generate()               (async_llm.py:805, 创建 RequestOutputCollector)
    -> AsyncLLM._add_request()           (async_llm.py:613, 注册 OutputProcessor + ZMQ 发给 EngineCore)
    -> EngineCoreProc.run_busy_loop()    (子进程独立调度、推理、采样)
    -> AsyncLLM.output_handler()         (async_llm.py:913, 收 ZMQ 结果 -> OutputProcessor -> 唤醒队列)
    -> JSONResponse                      (返回 OpenAI 格式 HTTP JSON)
"""

import asyncio
import json
import os
import time
import uuid

from fastapi import FastAPI
from fastapi.responses import JSONResponse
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
    stream: bool = False


@app.post("/v1/completions")
async def create_completion(req: CompletionReq):
    assert engine is not None
    request_id = f"cmpl-{uuid.uuid4().hex[:8]}"

    # 1. 与 vllm serve 一致: 用 Renderer 把原始 prompt 渲染/tokenize 成 EngineInput
    parsed = parse_model_prompt(engine.model_config, req.prompt)
    tok_params = engine.renderer.default_cmpl_tok_params
    (engine_input,) = engine.renderer.render_cmpl([parsed], tok_params)

    # 2. non-streaming 关键: output_kind=FINAL_ONLY, AsyncLLM.generate() 只在 finished 时 yield 最终结果
    sampling_params = SamplingParams(
        temperature=req.temperature,
        top_p=req.top_p,
        max_tokens=req.max_tokens,
        output_kind=RequestOutputKind.FINAL_ONLY,
    )

    # 3. 异步等待 AsyncLLM.generate() -> 内部经由 AsyncMPClient(ZMQ) + output_handler + RequestOutputCollector
    final_output = None
    async for res in engine.generate(engine_input, sampling_params, request_id):
        final_output = res

    assert final_output is not None
    choice = final_output.outputs[0]

    # 4. 组装 OpenAI 兼容的 HTTP JSON 响应
    payload = {
        "id": request_id,
        "object": "text_completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "text": choice.text,
                "finish_reason": choice.finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": len(final_output.prompt_token_ids or []),
            "completion_tokens": len(choice.token_ids),
            "total_tokens": len(final_output.prompt_token_ids or [])
            + len(choice.token_ids),
        },
    }
    return JSONResponse(content=payload)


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
        # 进程内 ASGI 调用: 等效于 curl POST /v1/completions, 但不监听真实端口, 调试极方便
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://local-asgi"
        ) as client:
            resp = await client.post(
                "/v1/completions",
                json={
                    "model": MODEL_NAME,
                    "prompt": "Hello, my name is",
                    "max_tokens": 16,
                    "temperature": 0.8,
                    "top_p": 0.95,
                    "stream": False,
                },
            )
            print(f"\nHTTP Status: {resp.status_code}")
            print("HTTP JSON Response:")
            print(json.dumps(resp.json(), indent=2, ensure_ascii=False))
    finally:
        engine.shutdown()
        engine = None


if __name__ == "__main__":
    asyncio.run(main())
