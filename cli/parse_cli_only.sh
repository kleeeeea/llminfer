#!/usr/bin/env bash
# 功能: 只解析 vLLM CLI 参数 (完全不调用大模型、不加载权重), 挂载 pdb++ 支持交互查看解析结果
#
# 用法:
#   bash /Users/l/klee_code/by_function/llm_infer/cli/parse_cli_only.sh
#   bash /Users/l/klee_code/by_function/llm_infer/cli/parse_cli_only.sh --prompt "Hi" --max-tokens 32
#   USE_PDB=0 bash /Users/l/klee_code/by_function/llm_infer/cli/parse_cli_only.sh   # 跳过 breakpoint() 直接打印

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

if [ "${USE_PDB:-1}" = "0" ]; then
    export PYTHONBREAKPOINT=0
fi

exec "$VENV_DIR/bin/python" "$SCRIPT_DIR/parse_cli_only.py" \
    --model Qwen/Qwen2.5-0.5B-Instruct \
    --dtype float32 \
    --max-model-len 128 \
    --max-num-seqs 1 \
    --tensor-parallel-size 1 \
    --enforce-eager \
    --prompt "Hello" \
    --max-tokens 5 \
    "$@"
