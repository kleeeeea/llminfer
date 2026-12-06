#!/usr/bin/env bash
# 参考: by_function/llm_infer/cli/cli.md
# 功能: 复用 vLLM 原生 EngineArgs CLI 参数运行 debug_generate.py (单进程模式 + pdb++ 美化)
#       注意: 当前版本 vllm-main 已移除 --device 参数, macOS 自动使用 CPU 后端。
#
# 用法:
#   bash /Users/l/klee_code/by_function/llm_infer/cli/debug_generate.sh
#   bash /Users/l/klee_code/by_function/llm_infer/cli/debug_generate.sh --prompt "Hello, my name is" --max-tokens 16
#   USE_PDB=0 bash /Users/l/klee_code/by_function/llm_infer/cli/debug_generate.sh   # 跳过 breakpoint() 直接跑完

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

if [ "${USE_PDB:-1}" = "0" ]; then
    export PYTHONBREAKPOINT=0
fi

exec "$VENV_DIR/bin/python" "$SCRIPT_DIR/debug_generate.py" \
    --model Qwen/Qwen2.5-0.5B-Instruct \
    --dtype float32 \
    --max-model-len 128 \
    --max-num-seqs 1 \
    --tensor-parallel-size 1 \
    --enforce-eager \
    --prompt "Hello" \
    --max-tokens 5 \
    "$@"
