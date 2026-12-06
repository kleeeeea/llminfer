#!/usr/bin/env bash
# 参考: by_function/llm_infer/offline_inference/slot_fn.md
# 功能: 只跑第 1 条 prompt ("Hello, my name is"), 从上到下串起 Prefill 完整因果链 (共 5 个 prefill 专属断点):
#         1. scheduler.py:1521                  [Scheduler 分配 KV Block] 决定 num_new_tokens=5 并 allocate_slots()
#         2. core.py:721                        [EngineCore 拿到 scheduler_output] 查看 num_scheduled_tokens / block_ids
#         3. standalone_model_runner.py:1058    [ModelRunner 生成地址簿] prepare_inputs + prepare_attn 刚算完 positions / block_tables / slot_mappings
#         4. cpu_attn.py:484                    [写 KV Cache] do_kv_cache_update -> key_cache, value_cache = kv_cache.chunk(2, dim=2) (避免多行调用 485 行断两遍)
#         5. cpu_attn.py:448                    [读 KV Cache] forward -> ops.cpu_attention_with_kv_cache()
#
# 按 c 依次命中的检查建议:
#   [BP 1 - scheduler.py:1521]
#     p request.num_tokens, request.num_computed_tokens, num_new_tokens   # 5, 0, 5
#     n; p new_blocks.get_block_ids()                                     # 分配到的物理块 (如 ([1],))
#   [BP 2 - core.py:721]
#     p scheduler_output.num_scheduled_tokens, scheduler_output.total_num_scheduled_tokens
#     p scheduler_output.scheduled_new_reqs[0].block_ids
#   [BP 3 - standalone_model_runner.py:1058]
#     p input_batch.positions, input_batch.query_start_loc, input_batch.seq_lens
#     p block_tables, slot_mappings                                       # block_table=[[1]] -> slot_mapping=[128..132]
#   [BP 4 - cpu_attn.py:484]
#     n; p key.shape, slot_mapping, key_cache.abs().sum()                 # 写入前 0.0 -> n -> 写入后非 0
#   [BP 5 - cpu_attn.py:448]
#     p query.shape, attn_metadata.block_table, attn_metadata.seq_lens    # 用刚写入的 KV Cache 算 Attention
#     (看完第 0 层后可 `disable 4 5` 再 `c` 跳过剩余 23 层)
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

if [ "${USE_PDB:-1}" = "1" ]; then
    exec "$VENV_DIR/bin/python" -c "import pdb, sys; sys.argv = ['pdb'] + sys.argv[1:]; pdb.main()" \
        -c "b $BP_SCHED_ALLOC" \
        -c "b $BP_ENGINE_STEP, bool(scheduler_output.scheduled_new_reqs)" \
        -c "b $BP_PREPARE_ATTN, bool(scheduler_output.scheduled_new_reqs)" \
        -c "b $BP_KV_WRITE, slot_mapping.numel() > 1 and int(slot_mapping[0]) >= 0" \
        -c "b $BP_KV_READ, attn_metadata.slot_mapping.numel() > 1 and int(attn_metadata.slot_mapping[0]) >= 0" \
        -c "continue" \
        "$SCRIPT_DIR/run_batch_offlineinference.py" "$@"
else
    exec "$VENV_DIR/bin/python" "$SCRIPT_DIR/run_batch_offlineinference.py" "$@"
fi
