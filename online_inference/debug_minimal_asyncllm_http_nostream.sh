#!/usr/bin/env bash
# 参考: by_function/llm_infer/online_inference/asyncllm_generate_return_http_response
# 功能: 不起真实网络端口, 用进程内 ASGI (httpx.ASGITransport -> FastAPI -> AsyncLLM)
#       一键跑通从 HTTP POST /v1/completions (stream=false) 到 HTTP JSON 输出的完整链路:
#         BP 1: minimal_asyncllm_http_nostream.py:49  FastAPI create_completion() 收到 HTTP 请求
#         BP 2: async_llm.py:805                      AsyncLLM.generate() -> await self.add_request(...)
#         BP 3: async_llm.py:613                      AsyncLLM._add_request() -> OutputProcessor + ZMQ 发给 EngineCore
#         BP 4: async_llm.py:913                      output_handler() 收到 EngineCoreOutputs (条件: len(outputs.outputs) > 0)
#
# 用法:
#   bash /Users/l/klee_code/by_function/llm_infer/online_inference/debug_minimal_asyncllm_http_nostream.sh
#   USE_PDB=0 bash /Users/l/klee_code/by_function/llm_infer/online_inference/debug_minimal_asyncllm_http_nostream.sh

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
# 避免 vllm-main commit 58142d6 里遗留的 multiproc_executor.py RemotePdb 断点拦截
export DEBUG_BEFORE_WORKER_ARM_FILE="/tmp/__vllm_disable_before_worker_pdb__"

BP_HTTP_ROUTE="$SCRIPT_DIR/minimal_asyncllm_http_nostream.py:49"
BP_ASYNC_GEN="$VLLM_DIR/vllm/v1/engine/async_llm.py:805"
BP_ASYNC_ADD="$VLLM_DIR/vllm/v1/engine/async_llm.py:613"
BP_OUT_HANDLER="$VLLM_DIR/vllm/v1/engine/async_llm.py:913"

if [ "${USE_PDB:-1}" = "1" ]; then
    exec "$VENV_DIR/bin/python" -c "import pdb, sys; sys.argv = ['pdb'] + sys.argv[1:]; pdb.main()" \
        -c "b $BP_HTTP_ROUTE" \
        -c "b $BP_ASYNC_GEN" \
        -c "b $BP_ASYNC_ADD" \
        -c "b $BP_OUT_HANDLER, len(outputs.outputs) > 0" \
        -c "continue" \
        "$SCRIPT_DIR/minimal_asyncllm_http_nostream.py" "$@"
else
    exec "$VENV_DIR/bin/python" "$SCRIPT_DIR/minimal_asyncllm_http_nostream.py" "$@"
fi
