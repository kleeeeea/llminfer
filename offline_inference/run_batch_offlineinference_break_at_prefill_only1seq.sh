#!/usr/bin/env bash
# 参考: by_function/llm_infer/offline_inference/slot_fn.md
#       by_function/llm_infer/offline_inference/prefill_output_stage.md
# 功能: 只跑第 1 条 prompt ("Hello, my name is"), 从上到下串起 Prefill 完整输入/KV/输出因果链 (共 8 个 prefill 专属断点):
#         [原有 BP 1-5: Scheduler -> ModelRunner -> KV 写/读]
#         1. scheduler.py:1521                  [Scheduler 分配 KV Block] 决定 num_new_tokens=5 并 allocate_slots()
#         2. core.py:721                        [EngineCore 拿到 scheduler_output] 查看 num_scheduled_tokens / block_ids
#         3. standalone_model_runner.py:1058    [ModelRunner 生成地址簿] prepare_inputs + prepare_attn 刚算完 positions / block_tables / slot_mappings
#         4. cpu_attn.py:484                    [写 KV Cache] do_kv_cache_update -> key_cache, value_cache = kv_cache.chunk(2, dim=2) (避免多行调用 485 行断两遍)
#         5. cpu_attn.py:448                    [读 KV Cache] forward -> ops.cpu_attention_with_kv_cache()
#         [新增 BP 6-8: Prefill Output 上游驱动与消费]
#         6. standalone_model_runner.py:834     [上游决定 logits_indices] prepare_inputs() 调用 combine_sampled_and_draft_tokens()
#         7. standalone_model_runner.py:1163    [暂存完整 hidden_states] model.forward 返回 [5, 896], 存入 execute_model_state
#         8. standalone_model_runner.py:935     [取最后 token 算 logits & 采样] sample() 中 hidden_states[input_batch.logits_indices]
#
# 按实际执行顺序命中的检查建议:
#   [BP 1 - scheduler.py:1521]
#     p request.num_tokens, request.num_computed_tokens, num_new_tokens   # 5, 0, 5
#     n; p new_blocks.get_block_ids()                                     # 分配到的物理块 (如 ([1],))
#   [BP 2 - core.py:721]
#     p scheduler_output.num_scheduled_tokens, scheduler_output.total_num_scheduled_tokens
#     p scheduler_output.scheduled_new_reqs[0].block_ids
#   [BP 6 - standalone_model_runner.py:834]  (在 prepare_inputs 内, 先于 BP 3 命中)
#     p query_start_loc, seq_lens, self.req_states.prefill_len[:num_reqs] # 上游驱动参数
#     n; p logits_indices                                                 # 算出 tensor([4])
#   [BP 3 - standalone_model_runner.py:1058]
#     p input_batch.positions, input_batch.query_start_loc, input_batch.seq_lens, input_batch.logits_indices
#     p block_tables, slot_mappings                                       # block_table=[[1]] -> slot_mapping=[128..132]
#   [BP 4 - cpu_attn.py:484]
#     n; p key.shape, slot_mapping, key_cache.abs().sum()                 # 写入前 0.0 -> n -> 写入后非 0
#   [BP 5 - cpu_attn.py:448]
#     p query.shape, attn_metadata.block_table, attn_metadata.seq_lens    # 用刚写入的 KV Cache 算 Attention
#     (看完第 0 层后可 `disable 4 5` 再 `c` 直接跳到 BP 7)
#   [BP 7 - standalone_model_runner.py:1163]
#     p hidden_states.shape, output_intermediate_tensors                  # [5, 896], None (暂存给 sample_tokens)
#   [BP 8 - standalone_model_runner.py:935]
#     p hidden_states.shape, input_batch.logits_indices                   # [5, 896], tensor([4])
#     n; p sample_hidden_states.shape                                     # [1, 896]
#     n; p logits.shape                                                   # [1, vocab_size]
#
# 用法:
#   bash /Users/l/klee_code/by_function/llm_infer/offline_inference/run_batch_offlineinference_break_at_prefill_only1seq.sh
#   USE_PDB=0 bash /Users/l/klee_code/by_function/llm_infer/offline_inference/run_batch_offlineinference_break_at_prefill_only1seq.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLM_INFER_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
VLLM_DIR="${VLLM_DIR:-$LLM_INFER_DIR/vllm-main}"
VENV_DIR="${VENV_DIR:-$VLLM_DIR/.venv}"
PDB_HOOK_DIR="${PDB_HOOK_DIR:-$LLM_INFER_DIR/pdb_hook}"

if [ ! -x "$VENV_DIR/bin/python" ]; then
    echo "错误: 未找到 $VENV_DIR/bin/python, 请先运行 setup_run_hello.sh 完成安装" >&2
    exit 1
fi

export VIRTUAL_ENV="$VENV_DIR"
export PATH="$VENV_DIR/bin:$PATH"
export PYTHONPATH="$PDB_HOOK_DIR${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_CPU_KVCACHE_SPACE="${VLLM_CPU_KVCACHE_SPACE:-1}"
export VLLM_ENABLE_V1_MULTIPROCESSING="${VLLM_ENABLE_V1_MULTIPROCESSING:-0}"
export PDBRC_PY="${PDBRC_PY:-/Users/l/klee_code/shell_common/config/_data/.pdbrc.py}"
export NUM_PROMPTS=1

BP_SCHED_ALLOC="$VLLM_DIR/vllm/v1/core/sched/scheduler.py:1521"
BP_ENGINE_STEP="$VLLM_DIR/vllm/v1/engine/core.py:721"
BP_PREPARE_ATTN="$VLLM_DIR/vllm/v1/worker/cpu/standalone_model_runner.py:1058"
BP_KV_WRITE="$VLLM_DIR/vllm/v1/attention/backends/cpu_attn.py:484"
BP_KV_READ="$VLLM_DIR/vllm/v1/attention/backends/cpu_attn.py:448"
#断点 1 — Scheduler 决定本轮 token 数并分配物理块：scheduler.py:1521
#waiting 队列新请求刚算完 num_new_tokens = 5 - 0，正要调 self.kv_cache_manager.allocate_slots(...)。
#推荐看：p request.num_tokens, request.num_computed_tokens, num_new_tokens，按 n 后看 p new_blocks.get_block_ids()。
#断点 2 — EngineCore 收到 scheduler_output：core.py:721（条件 bool(scheduler_output.scheduled_new_reqs)）
#推荐看：p scheduler_output.num_scheduled_tokens, scheduler_output.scheduled_new_reqs[0].block_ids。
#断点 3 — ModelRunner 把调度指令翻译成 Tensor 地址簿：standalone_model_runner.py:1058（prepare_inputs() + prepare_attn() 刚执行完，条件 bool(scheduler_output.scheduled_new_reqs)）
#推荐看：p input_batch.positions, input_batch.query_start_loc, input_batch.seq_lens, block_tables, slot_mappings（亲眼看到 block_tables=[[1]] + positions=[0..4] 变成 slot_mappings=[128..132]）。
#断点 4 — 底层写入 KV Cache：cpu_attn.py:485（ops.cpu_attn_reshape_and_cache(...) 之前）
#断点 5 — 底层读取 KV Cache 算 Attention：cpu_attn.py:448（ops.cpu_attention_with_kv_cache(...) 之前；看完第 0 层后 disable 4 5 再 c 即可跑完）

BP_LOGITS_INDICES="$VLLM_DIR/vllm/v1/worker/cpu/standalone_model_runner.py:834"
BP_SAVE_HIDDEN="$VLLM_DIR/vllm/v1/worker/cpu/standalone_model_runner.py:1163"
BP_SAMPLE_SLICE="$VLLM_DIR/vllm/v1/worker/cpu/standalone_model_runner.py:935"
#BP 6（上游决定采样位置 logits_indices）：standalone_model_runner.py:834（条件 bool(scheduler_output.scheduled_new_reqs)）
#位于 prepare_inputs() 内（实际执行顺序在 BP 2 和 BP 3 之间），调用 combine_sampled_and_draft_tokens(...) 根据 query_start_loc、seq_lens、prefill_len 算出 logits_indices = tensor([4])。
#BP 7（Model Forward 返回后暂存完整 hidden_states）：standalone_model_runner.py:1163（条件 bool(scheduler_output.scheduled_new_reqs)）
#跑完 24 层返回 hidden_states（[5, 896]，此时 5 个 token 都还在），暂存进 self.execute_model_state，execute_model() 返回 None 交给后续 sample_tokens()。
#BP 8（抽取最后一个 token 的 Hidden State → 算 Logits → 采样）：standalone_model_runner.py:935（条件 hidden_states.shape[0] > 1）
#停在 sample_hidden_states = hidden_states[input_batch.logits_indices]，按 n 可依次看到 [5, 896] → [1, 896] → [1, vocab_size] → self.sampler(logits, input_batch)。

if [ "${USE_PDB:-1}" = "1" ]; then
    exec "$VENV_DIR/bin/python" -c "import pdb, sys; sys.argv = ['pdb'] + sys.argv[1:]; pdb.main()" \
        -c "b $BP_SCHED_ALLOC" \
        -c "b $BP_ENGINE_STEP, bool(scheduler_output.scheduled_new_reqs)" \
        -c "b $BP_PREPARE_ATTN, bool(scheduler_output.scheduled_new_reqs)" \
        -c "b $BP_KV_WRITE, slot_mapping.numel() > 1 and int(slot_mapping[0]) >= 0" \
        -c "b $BP_KV_READ, attn_metadata.slot_mapping.numel() > 1 and int(attn_metadata.slot_mapping[0]) >= 0" \
        -c "b $BP_LOGITS_INDICES, bool(scheduler_output.scheduled_new_reqs)" \
        -c "b $BP_SAVE_HIDDEN, bool(scheduler_output.scheduled_new_reqs)" \
        -c "b $BP_SAMPLE_SLICE, hidden_states.shape[0] > 1" \
        -c "continue" \
        "$SCRIPT_DIR/run_batch_offlineinference.py" "$@"
else
    exec "$VENV_DIR/bin/python" "$SCRIPT_DIR/run_batch_offlineinference.py" "$@"
fi
