#!/usr/bin/env bash
# 功能: 在 vllm-main/.venv 中安装 ipython (支持 pdb++ 中按 `i` / `interact` 进入 IPython 交互环境)
# 用法: bash /Users/l/klee_code/by_function/llm_infer/install_ipython.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VLLM_DIR="${VLLM_DIR:-$SCRIPT_DIR/vllm-main}"
VENV_DIR="${VENV_DIR:-$VLLM_DIR/.venv}"

if [ ! -x "$VENV_DIR/bin/python" ]; then
    echo "错误: 未找到 $VENV_DIR/bin/python, 请先运行 setup_run_hello.sh 完成安装" >&2
    exit 1
fi

if "$VENV_DIR/bin/python" -c "import IPython" >/dev/null 2>&1; then
    echo "==> IPython 已安装, 跳过"
else
    echo "==> 在 $VENV_DIR 中安装 ipython"
    VIRTUAL_ENV="$VENV_DIR" uv pip install ipython
fi

"$VENV_DIR/bin/python" -c "import IPython; print(f'IPython={IPython.__version__} ({IPython.__file__})')"
