#!/usr/bin/env bash
# 功能: 调试最小可运行示例 minimal_output_processor_add_request.py (不加载模型权重, 秒级启动)
#       默认在 2 个核心入口打断点:
#         BP 1: output_processor.py:713  OutputProcessor.add_request()     -> RequestState.from_new_request()
#         BP 2: output_processor.py:877  OutputProcessor.process_outputs() -> req_state.make_request_output() & _finish_request()
#
# 用法:
#   bash /Users/l/klee_code/by_function/llm_infer/offline_inference/debug_minimal_output_processor_add_request.sh
#   USE_PDB=0 bash /Users/l/klee_code/by_function/llm_infer/offline_inference/debug_minimal_output_processor_add_request.sh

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

BP_ADD_REQ="$VLLM_DIR/vllm/v1/engine/output_processor.py:713"
BP_PROC_OUT="$VLLM_DIR/vllm/v1/engine/output_processor.py:877"

if [ "${USE_PDB:-1}" = "1" ]; then
    exec "$VENV_DIR/bin/python" -c "import pdb, sys; sys.argv = ['pdb'] + sys.argv[1:]; pdb.main()" \
        -c "b $BP_ADD_REQ" \
        -c "b $BP_PROC_OUT" \
        -c "continue" \
        "$SCRIPT_DIR/minimal_output_processor_add_request.py" "$@"
else
    exec "$VENV_DIR/bin/python" "$SCRIPT_DIR/minimal_output_processor_add_request.py" "$@"
fi
