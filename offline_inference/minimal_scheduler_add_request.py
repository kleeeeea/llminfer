"""最小可运行的 Scheduler.add_request() + schedule() + update_from_output() 示例。

完全不加载模型权重、不调用 LLM forward，直接独立验证 Scheduler 的完整状态机:
  1. scheduler.add_request(req)               -> 入队 self.requests & self.waiting (status=WAITING)
  2. prefill_out = scheduler.schedule()       -> Prefill 调度 5 个 token、分配物理 KV Block (status=RUNNING)
  3. scheduler.update_from_output(...)        -> 喂入模拟采样结果 [8515]，更新同一 Request 的 output_token_ids
  4. decode_out = scheduler.schedule()        -> Decode 调度 1 个新 token (走 scheduled_cached_reqs)
"""

import time

import torch

from vllm import SamplingParams
from vllm.engine.arg_utils import EngineArgs
from vllm.sampling_params import RequestOutputKind
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    ManagerConfig,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager


def main():
    block_size = 128
    num_blocks = 341  # 与 Qwen2.5-0.5B-Instruct CPU 1GiB KV Cache 实测一致

    vllm_config = EngineArgs(
        model="Qwen/Qwen2.5-0.5B-Instruct",
        dtype="float32",
        max_model_len=128,
        enforce_eager=True,
    ).create_engine_config()
    vllm_config.cache_config.block_size = block_size
    vllm_config.cache_config.num_gpu_blocks = num_blocks

    attn_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.float32,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup(
                kv_cache_specs={
                    f"model.layers.{i}.self_attn.attn": attn_spec for i in range(24)
                },
                manager_config=ManagerConfig(
                    FullAttentionManager, FullAttentionManager.Params()
                ),
                block_size=block_size,
            )
        ],
    )

    scheduler = Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=block_size,
        collect_stats=False,
    )

    sampling_params = SamplingParams(
        temperature=0.8,
        top_p=0.95,
        max_tokens=16,
        stop_token_ids=[151643],
        output_kind=RequestOutputKind.FINAL_ONLY,
    )
    req = Request(
        request_id="0",
        prompt_token_ids=[9707, 11, 847, 829, 374],  # "Hello, my name is" (5 tokens)
        mm_features=None,
        sampling_params=sampling_params,
        pooling_params=None,
        arrival_time=time.time(),
    )

    # 1. Scheduler.add_request()
    scheduler.add_request(req)
    print("[1] After scheduler.add_request(req):")
    print(f"    requests keys = {list(scheduler.requests.keys())}")
    print(f"    waiting len   = {len(scheduler.waiting)}, running len = {len(scheduler.running)}")
    print(f"    req.status    = {req.status}, num_computed_tokens = {req.num_computed_tokens}")
    assert req.request_id in scheduler.requests
    assert len(scheduler.waiting) == 1
    assert req.status == RequestStatus.WAITING

    # 2. 第 1 次 schedule() -> Prefill (5 个 prompt token)
    prefill_out = scheduler.schedule()
    print("\n[2] After 1st scheduler.schedule() [Prefill]:")
    print(f"    num_scheduled_tokens = {prefill_out.num_scheduled_tokens}")
    print(f"    scheduled_new_reqs   = {[r.req_id for r in prefill_out.scheduled_new_reqs]}")
    print(f"    allocated block_ids  = {prefill_out.scheduled_new_reqs[0].block_ids}")
    print(f"    waiting len = {len(scheduler.waiting)}, running len = {len(scheduler.running)}, req.status = {req.status}")
    assert prefill_out.num_scheduled_tokens == {"0": 5}
    assert req.status == RequestStatus.RUNNING

    # 3. 喂入模拟采样输出 (不跑模型, 直接用前面实测第 1 个生成的 token 8515=" Alex")
    mock_runner_output = ModelRunnerOutput(
        req_ids=["0"],
        sampled_token_ids=[[8515]],
    )
    engine_outputs = scheduler.update_from_output(prefill_out, mock_runner_output)
    print("\n[3] After scheduler.update_from_output(prefill_out, mock_token=[8515]):")
    print(f"    req.num_computed_tokens = {req.num_computed_tokens}")
    print(f"    engine_outputs          = {engine_outputs}")
    assert req.num_computed_tokens == 5
    assert list(req.output_token_ids) == [8515]

    # 4. 第 2 次 schedule() -> Decode (只调度 1 个新 token)
    decode_out = scheduler.schedule()
    print("\n[4] After 2nd scheduler.schedule() [Decode]:")
    print(f"    num_scheduled_tokens  = {decode_out.num_scheduled_tokens}")
    print(f"    scheduled_new_reqs    = {decode_out.scheduled_new_reqs}")
    print(f"    scheduled_cached_reqs = {decode_out.scheduled_cached_reqs.req_ids}")
    assert decode_out.num_scheduled_tokens == {"0": 1}
    assert len(decode_out.scheduled_new_reqs) == 0
    assert decode_out.scheduled_cached_reqs.req_ids == ["0"]

    print("\n==> Scheduler 独立验证全部通过 ✅")


if __name__ == "__main__":
    main()
