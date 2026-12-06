#!/usr/bin/env bash
# 功能: 调试流式 Reasoning + Tool Calling 联合示例 minimal_asyncllm_http_stream_tool_reasoning.py
#       默认打好 3 个断点:
#         BP 1: minimal_asyncllm_http_stream_tool_reasoning.py:103  Stage 1: reasoning_parser.extract_reasoning_streaming(...)
#         BP 2: minimal_asyncllm_http_stream_tool_reasoning.py:126  Stage 2: tool_parser.extract_tool_calls_streaming(...)
#         BP 3: minimal_asyncllm_http_stream_tool_reasoning.py:166  推送 SSE chunk (reasoning / tool_calls)
#
# 用法:
#   bash /Users/l/klee_code/by_function/llm_infer/online_inference/debug_minimal_asyncllm_http_stream_tool_reasoning.sh
#   USE_PDB=0 bash /Users/l/klee_code/by_function/llm_infer/online_inference/debug_minimal_asyncllm_http_stream_tool_reasoning.sh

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
export PDBRC_PY="${PDBRC_PY:-/Users/l/klee_code/shell_common/config/_data/.pdbrc.py}"
export DEBUG_BEFORE_WORKER_ARM_FILE="/tmp/__vllm_disable_before_worker_pdb__"

BP_REASONING="$SCRIPT_DIR/minimal_asyncllm_http_stream_tool_reasoning.py:103"
BP_TOOL="$SCRIPT_DIR/minimal_asyncllm_http_stream_tool_reasoning.py:126"
BP_YIELD="$SCRIPT_DIR/minimal_asyncllm_http_stream_tool_reasoning.py:166"

if [ "${USE_PDB:-1}" = "1" ]; then
    exec "$VENV_DIR/bin/python" -c "import pdb, sys; sys.argv = ['pdb'] + sys.argv[1:]; pdb.main()" \
        -c "b $BP_REASONING" \
        -c "b $BP_TOOL" \
        -c "b $BP_YIELD" \
        -c "continue" \
        "$SCRIPT_DIR/minimal_asyncllm_http_stream_tool_reasoning.py" "$@"
else
    exec "$VENV_DIR/bin/python" "$SCRIPT_DIR/minimal_asyncllm_http_stream_tool_reasoning.py" "$@"
fi
