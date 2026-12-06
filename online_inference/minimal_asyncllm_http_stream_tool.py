"""最小可运行的 AsyncLLM 流式 Tool Calling 示例 (无 reasoning 模式, Qwen2.5 + vLLM hermes ToolParser)。

使用进程内 ASGI (httpx.ASGITransport -> FastAPI StreamingResponse -> AsyncLLM),
展示流式推理时如何把模型输出的 `<tool_call>...</tool_call>` 实时解析为 OpenAI `delta.tool_calls`:
  1. 定义 `run_bash(command)` 工具并通过 chat template (`tools=...`) 注入 prompt
  2. SamplingParams.output_kind = RequestOutputKind.DELTA, skip_special_tokens = False
  3. 每步调用 vLLM 内置 `ToolParserManager.get_tool_parser("hermes")` 的
     `extract_tool_calls_streaming(...)` 拆出 `delta.tool_calls` (函数名与流式 arguments 片段)
  4. 按 OpenAI chat.completion.chunk SSE 格式推送，并在客户端逐块打印与重组完整工具调用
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
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.sampling_params import RequestOutputKind
from vllm.tool_parsers import ToolParserManager
from vllm.v1.engine.async_llm import AsyncLLM

# 先用无 reasoning 模式的 Qwen2.5-0.5B-Instruct (支持 hermes 格式 tool_call)
MODEL_NAME = os.environ.get("MODEL", "Qwen/Qwen2.5-0.5B-Instruct")

engine: AsyncLLM | None = None
app = FastAPI()


class ChatToolReq(BaseModel):
    model: str = MODEL_NAME
    messages: list[dict[str, str]]
    tools: list[dict]
    max_tokens: int = 128
    temperature: float = 0.0
    stream: bool = True


@app.post("/v1/chat/completions")
async def create_chat_completion(req: ChatToolReq):
    assert engine is not None
    request_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"
    created = int(time.time())

    # 1. 用 tokenizer 的 chat template 注入 tools schema (Qwen2.5 原生支持 tools 参数)
    tokenizer = engine.renderer.tokenizer
    prompt_token_ids = tokenizer.apply_chat_template(
        req.messages,
        tools=req.tools,
        tokenize=True,
        add_generation_prompt=True,
    )
    if not isinstance(prompt_token_ids, list):
        prompt_token_ids = list(prompt_token_ids["input_ids"])
    engine_input = {
        "type": "token",
        "prompt_token_ids": prompt_token_ids,
    }

    # 2. skip_special_tokens=False 保留 <tool_call> / </tool_call>, 交给 hermes ToolParser 解析
    sampling_params = SamplingParams(
        temperature=req.temperature,
        max_tokens=req.max_tokens,
        output_kind=RequestOutputKind.DELTA,
        skip_special_tokens=False,
    )

    tool_parser_cls = ToolParserManager.get_tool_parser("hermes")
    tool_parser = tool_parser_cls(tokenizer)
    vllm_chat_req = ChatCompletionRequest(
        model=req.model,
        messages=req.messages,
        tools=req.tools,
        stream=True,
    )

    async def event_generator():
        previous_text = ""
        previous_token_ids: list[int] = []
        has_tool_call = False

        async for res in engine.generate(engine_input, sampling_params, request_id):
            choice = res.outputs[0]
            delta_text = choice.text
            delta_token_ids = list(choice.token_ids)
            current_text = previous_text + delta_text
            current_token_ids = previous_token_ids + delta_token_ids

            delta_msg = tool_parser.extract_tool_calls_streaming(
                previous_text=previous_text,
                current_text=current_text,
                delta_text=delta_text,
                previous_token_ids=previous_token_ids,
                current_token_ids=current_token_ids,
                delta_token_ids=delta_token_ids,
                request=vllm_chat_req,
            )

            previous_text = current_text
            previous_token_ids = current_token_ids

            delta_payload: dict = {}
            if delta_msg is not None:
                if delta_msg.content:
                    delta_payload["content"] = delta_msg.content
                if delta_msg.tool_calls:
                    has_tool_call = True
                    delta_payload["tool_calls"] = [
                        tc.model_dump(exclude_none=True) for tc in delta_msg.tool_calls
                    ]

            finish_reason = choice.finish_reason
            if finish_reason == "stop" and has_tool_call:
                finish_reason = "tool_calls"

            if delta_payload or finish_reason is not None:
                chunk = {
                    "id": request_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req.model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": delta_payload,
                            "finish_reason": finish_reason,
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
        max_model_len=512,
        max_num_seqs=1,
        enforce_eager=True,
    )
    engine = AsyncLLM.from_engine_args(engine_args)
    try:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "run_bash",
                    "description": "Run a bash command in the shell.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {
                                "type": "string",
                                "description": "The bash command to execute, e.g. pwd",
                            }
                        },
                        "required": ["command"],
                    },
                },
            }
        ]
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
                            "content": "Call the run_bash tool with command 'pwd' to print the current directory.",
                        }
                    ],
                    "tools": tools,
                    "max_tokens": 128,
                    "temperature": 0.0,
                    "stream": True,
                },
            ) as resp:
                print(
                    f"\nHTTP Status: {resp.status_code}, Content-Type: {resp.headers.get('content-type')}"
                )
                print("SSE Stream Deltas (tool_calls vs content):")
                assembled_calls: dict[int, dict[str, str]] = {}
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
                        if "content" in delta:
                            content_parts.append(delta["content"])
                            print(f"  [{chunk_idx:02d}] [CONTENT]   {delta['content']!r}")
                        if "tool_calls" in delta:
                            for tc in delta["tool_calls"]:
                                idx = tc.get("index", 0)
                                slot = assembled_calls.setdefault(
                                    idx, {"id": "", "name": "", "arguments": ""}
                                )
                                if tc.get("id"):
                                    slot["id"] = tc["id"]
                                fn = tc.get("function") or {}
                                if fn.get("name"):
                                    slot["name"] += fn["name"]
                                if fn.get("arguments"):
                                    slot["arguments"] += fn["arguments"]
                                print(f"  [{chunk_idx:02d}] [TOOL_CALL] {tc}")
                        if finish is not None:
                            print(f"  [{chunk_idx:02d}] [FINISH]    finish_reason={finish!r}")
                        chunk_idx += 1

                if content_parts:
                    print("\n--- Reassembled Content ---")
                    print("".join(content_parts))
                print("\n--- Reassembled Tool Calls ---")
                print(json.dumps(assembled_calls, indent=2, ensure_ascii=False))
    finally:
        engine.shutdown()
        engine = None


if __name__ == "__main__":
    asyncio.run(main())
