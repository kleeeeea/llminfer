"""最小可运行的 AsyncLLM 流式 Reasoning + Tool Calling 联合解析示例 (Qwen3-0.6B)。

串联 vLLM 内置的两个流式解析器 (与 `vllm serve --reasoning-parser qwen3 --tool-call-parser hermes` 一致):
  1. Stage 1 - ReasoningParser ("qwen3"):
     实时从 `<think>...</think>` 中拆出 `delta.reasoning` 与思考结束后的 `content_delta`
  2. Stage 2 - ToolParser ("hermes"):
     把思考结束后的 `content_delta` 喂给 `tool_parser.extract_tool_calls_streaming(...)`,
     实时把 `<tool_call>...</tool_call>` 拆成 OpenAI `delta.tool_calls` (函数名与流式 arguments 片段)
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
from vllm.reasoning import ReasoningParserManager
from vllm.sampling_params import RequestOutputKind
from vllm.tool_parsers import ToolParserManager
from vllm.v1.engine.async_llm import AsyncLLM

MODEL_NAME = os.environ.get("MODEL", "Qwen/Qwen3-0.6B")

engine: AsyncLLM | None = None
app = FastAPI()


class ChatToolReasoningReq(BaseModel):
    model: str = MODEL_NAME
    messages: list[dict[str, str]]
    tools: list[dict]
    max_tokens: int = 256
    temperature: float = 0.0
    stream: bool = True


@app.post("/v1/chat/completions")
async def create_chat_completion(req: ChatToolReasoningReq):
    assert engine is not None
    request_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"
    created = int(time.time())

    # 1. 用 Qwen3 chat template 同时开启 thinking + 注入 tools schema
    tokenizer = engine.renderer.tokenizer
    prompt_token_ids = tokenizer.apply_chat_template(
        req.messages,
        tools=req.tools,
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

    # 2. skip_special_tokens=False 保留 <think>/<tool_call> 标签供两个 parser 依次解析
    sampling_params = SamplingParams(
        temperature=req.temperature,
        max_tokens=req.max_tokens,
        output_kind=RequestOutputKind.DELTA,
        skip_special_tokens=False,
    )

    reasoning_parser = ReasoningParserManager.get_reasoning_parser("qwen3")(tokenizer)
    reasoning_parser.set_prompt_token_ids(prompt_token_ids)

    tool_parser = ToolParserManager.get_tool_parser("hermes")(tokenizer)
    vllm_chat_req = ChatCompletionRequest(
        model=req.model,
        messages=req.messages,
        tools=req.tools,
        stream=True,
    )

    async def event_generator():
        # Stage 1 状态 (原始输出 -> reasoning + post-think content)
        prev_text = ""
        prev_token_ids: list[int] = []
        # Stage 2 状态 (post-think content -> tool_calls + plain content)
        tool_prev_text = ""
        tool_prev_token_ids: list[int] = []
        has_tool_call = False

        async for res in engine.generate(engine_input, sampling_params, request_id):
            choice = res.outputs[0]
            delta_text = choice.text
            delta_token_ids = list(choice.token_ids)
            curr_text = prev_text + delta_text
            curr_token_ids = prev_token_ids + delta_token_ids

            # Stage 1: 解析 Reasoning
            r_delta = reasoning_parser.extract_reasoning_streaming(
                previous_text=prev_text,
                current_text=curr_text,
                delta_text=delta_text,
                previous_token_ids=prev_token_ids,
                current_token_ids=curr_token_ids,
                delta_token_ids=delta_token_ids,
            )
            prev_text = curr_text
            prev_token_ids = curr_token_ids

            delta_payload: dict = {}
            content_after_think = ""
            if r_delta is not None:
                if r_delta.reasoning:
                    delta_payload["reasoning"] = r_delta.reasoning
                if r_delta.content:
                    content_after_think = r_delta.content

            # Stage 2: 把 </think> 之后的内容喂给 ToolParser 解析工具调用
            if content_after_think:
                tool_curr_text = tool_prev_text + content_after_think
                tool_curr_token_ids = tool_prev_token_ids + delta_token_ids
                t_delta = tool_parser.extract_tool_calls_streaming(
                    previous_text=tool_prev_text,
                    current_text=tool_curr_text,
                    delta_text=content_after_think,
                    previous_token_ids=tool_prev_token_ids,
                    current_token_ids=tool_curr_token_ids,
                    delta_token_ids=delta_token_ids,
                    request=vllm_chat_req,
                )
                tool_prev_text = tool_curr_text
                tool_prev_token_ids = tool_curr_token_ids

                if t_delta is not None:
                    if t_delta.content:
                        delta_payload["content"] = t_delta.content
                    if t_delta.tool_calls:
                        has_tool_call = True
                        delta_payload["tool_calls"] = [
                            tc.model_dump(exclude_none=True)
                            for tc in t_delta.tool_calls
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
        max_model_len=640,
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
                            "content": "What is the current working directory?",
                        }
                    ],
                    "tools": tools,
                    "max_tokens": 320,
                    "temperature": 0.6,
                    "stream": True,
                },
            ) as resp:
                print(
                    f"\nHTTP Status: {resp.status_code}, Content-Type: {resp.headers.get('content-type')}"
                )
                print("SSE Stream Deltas (reasoning -> tool_calls):")
                reasoning_parts: list[str] = []
                content_parts: list[str] = []
                assembled_calls: dict[int, dict[str, str]] = {}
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

                print("\n--- Reassembled Reasoning ---")
                print("".join(reasoning_parts))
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
