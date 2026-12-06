#!/usr/bin/env bash
# 功能: 调试最小可运行示例 minimal_engine_core_add_request.py (直连 EngineCore)
#       默认在两个核心入口打断点:
#         BP 1: core.py:568  EngineCore.add_request() -> 校验并交给 Scheduler.add_request()
#         BP 2: core.py:718  EngineCore.step()        -> Schedule -> execute_model -> sample_tokens -> update_from_output
#
# 用法:
#   bash /Users/l/klee_code/by_function/llm_infer/offline_inference/debug_minimal_engine_core_add_request.sh
#   USE_PDB=0 bash /Users/l/klee_code/by_function/llm_infer/offline_inference/debug_minimal_engine_core_add_request.sh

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

BP_ADD_REQ="$VLLM_DIR/vllm/v1/engine/core.py:568"
BP_STEP="$VLLM_DIR/vllm/v1/engine/core.py:718"

if [ "${USE_PDB:-1}" = "1" ]; then
    exec "$VENV_DIR/bin/python" -c "import pdb, sys; sys.argv = ['pdb'] + sys.argv[1:]; pdb.main()" \
        -c "b $BP_ADD_REQ" \
        -c "b $BP_STEP" \
        -c "continue" \
        "$SCRIPT_DIR/minimal_engine_core_add_request.py" "$@"
else
    exec "$VENV_DIR/bin/python" "$SCRIPT_DIR/minimal_engine_core_add_request.py" "$@"
fi
