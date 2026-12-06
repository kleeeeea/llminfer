#!/usr/bin/env bash
# 功能: 调试最小可运行示例 minimal_input_processor.py (不加载模型权重, 秒级启动)
#       默认在 InputProcessor.process_inputs() 的 input_processor.py:592 (return EngineCoreRequest) 打断点,
#       挂载 pdb_hook/sitecustomize.py 支持 pdb++ 与 PyCharm 可点击路径。
#
# 用法:
#   bash /Users/l/klee_code/by_function/llm_infer/offline_inference/debug_minimal_input_processor.sh
#   USE_PDB=0 bash /Users/l/klee_code/by_function/llm_infer/offline_inference/debug_minimal_input_processor.sh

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

BP_PROCESS_INPUTS="$VLLM_DIR/vllm/v1/engine/input_processor.py:592"

if [ "${USE_PDB:-1}" = "1" ]; then
    exec "$VENV_DIR/bin/python" -c "import pdb, sys; sys.argv = ['pdb'] + sys.argv[1:]; pdb.main()" \
        -c "b $BP_PROCESS_INPUTS" \
        -c "continue" \
        "$SCRIPT_DIR/minimal_input_processor.py" "$@"
else
    exec "$VENV_DIR/bin/python" "$SCRIPT_DIR/minimal_input_processor.py" "$@"
fi
