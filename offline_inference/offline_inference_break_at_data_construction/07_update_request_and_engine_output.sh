#!/usr/bin/env bash
# [07/08] 消费 ModelRunnerOutput / 更新同一个 Request / 构建 EngineCoreOutput:
#         Scheduler.update_from_output() -> scheduler.py:2407
# 命中后可查: p model_runner_output.sampled_token_ids, scheduler_output.num_scheduled_tokens

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OFFLINE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
LLM_INFER_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
VLLM_DIR="${VLLM_DIR:-$LLM_INFER_DIR/vllm-main}"
VENV_DIR="${VENV_DIR:-$VLLM_DIR/.venv}"
PDB_HOOK_DIR="${PDB_HOOK_DIR:-$LLM_INFER_DIR/pdb_hook}"

export VIRTUAL_ENV="$VENV_DIR"
export PATH="$VENV_DIR/bin:$PATH"
export PYTHONPATH="$PDB_HOOK_DIR${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_CPU_KVCACHE_SPACE="${VLLM_CPU_KVCACHE_SPACE:-1}"
export VLLM_ENABLE_V1_MULTIPROCESSING="${VLLM_ENABLE_V1_MULTIPROCESSING:-0}"
export PDBRC_PY="${PDBRC_PY:-/Users/l/klee_code/shell_common/config/_data/.pdbrc.py}"

BP="$VLLM_DIR/vllm/v1/core/sched/scheduler.py:2407"

if [ "${USE_PDB:-1}" = "1" ]; then
    exec "$VENV_DIR/bin/python" -c "import pdb, sys; sys.argv = ['pdb'] + sys.argv[1:]; pdb.main()" \
        -c "b $BP" \
        -c "continue" \
        "$OFFLINE_DIR/run_batch_offlineinference.py" "$@"
else
    exec "$VENV_DIR/bin/python" "$OFFLINE_DIR/run_batch_offlineinference.py" "$@"
fi
