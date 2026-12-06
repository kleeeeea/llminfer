#!/usr/bin/env bash
# 功能: 调试最小可运行示例 minimal_scheduler_add_request.py (不加载模型权重, 秒级独立验证 Scheduler)
#       默认在 3 个核心入口打断点:
#         BP 1: scheduler.py:3203  Scheduler.add_request()        -> Request 入队 waiting
#         BP 2: scheduler.py:736   Scheduler.schedule()           -> Prefill(5 tokens) / Decode(1 token)
#         BP 3: scheduler.py:2407  Scheduler.update_from_output() -> 用模拟采样 token 更新同一个 Request
#
# 用法:
#   bash /Users/l/klee_code/by_function/llm_infer/offline_inference/debug_minimal_scheduler_add_request.sh
#   USE_PDB=0 bash /Users/l/klee_code/by_function/llm_infer/offline_inference/debug_minimal_scheduler_add_request.sh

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
export PDBRC_PY="${PDBRC_PY:-/Users/l/klee_code/shell_common/config/_data/.pdbrc.py}"

BP_ADD_REQ="$VLLM_DIR/vllm/v1/core/sched/scheduler.py:3203"
BP_SCHEDULE="$VLLM_DIR/vllm/v1/core/sched/scheduler.py:736"
BP_UPDATE="$VLLM_DIR/vllm/v1/core/sched/scheduler.py:2407"

if [ "${USE_PDB:-1}" = "1" ]; then
    exec "$VENV_DIR/bin/python" -c "import pdb, sys; sys.argv = ['pdb'] + sys.argv[1:]; pdb.main()" \
        -c "b $BP_ADD_REQ" \
        -c "b $BP_SCHEDULE" \
        -c "b $BP_UPDATE" \
        -c "continue" \
        "$SCRIPT_DIR/minimal_scheduler_add_request.py" "$@"
else
    exec "$VENV_DIR/bin/python" "$SCRIPT_DIR/minimal_scheduler_add_request.py" "$@"
fi
