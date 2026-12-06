#!/usr/bin/env bash
# 功能: 调试流式 Tool Calling 示例 minimal_asyncllm_http_stream_tool.py (无 reasoning, Qwen2.5 + hermes ToolParser)
#       默认打好 3 个断点:
#         BP 1: minimal_asyncllm_http_stream_tool.py:49   create_chat_completion() 入口
#         BP 2: minimal_asyncllm_http_stream_tool.py:96   调用 tool_parser.extract_tool_calls_streaming(...) 拆分 tool_calls delta
#         BP 3: minimal_asyncllm_http_stream_tool.py:137  推送 SSE chunk (含 delta.tool_calls)
#
# 用法:
#   bash /Users/l/klee_code/by_function/llm_infer/online_inference/debug_minimal_asyncllm_http_stream_tool.sh
#   USE_PDB=0 bash /Users/l/klee_code/by_function/llm_infer/online_inference/debug_minimal_asyncllm_http_stream_tool.sh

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

BP_ROUTE="$SCRIPT_DIR/minimal_asyncllm_http_stream_tool.py:49"
BP_PARSE="$SCRIPT_DIR/minimal_asyncllm_http_stream_tool.py:96"
BP_YIELD="$SCRIPT_DIR/minimal_asyncllm_http_stream_tool.py:137"

if [ "${USE_PDB:-1}" = "1" ]; then
    exec "$VENV_DIR/bin/python" -c "import pdb, sys; sys.argv = ['pdb'] + sys.argv[1:]; pdb.main()" \
        -c "b $BP_ROUTE" \
        -c "b $BP_PARSE" \
        -c "b $BP_YIELD" \
        -c "continue" \
        "$SCRIPT_DIR/minimal_asyncllm_http_stream_tool.py" "$@"
else
    exec "$VENV_DIR/bin/python" "$SCRIPT_DIR/minimal_asyncllm_http_stream_tool.py" "$@"
fi
