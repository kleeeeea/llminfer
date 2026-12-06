#!/usr/bin/env bash
# 功能: 使用 vllm-main/.venv 运行离线推理脚本 run_batch_offlineinference.py
#       默认开启 VLLM_ENABLE_V1_MULTIPROCESSING=0 (单进程 InprocClient, 可用 pdb 一镜到底单步追踪),
#       默认以 pdb++ 启动并在 check_stop() 函数内部真正判定 stop 的分支上打断点:
#         vllm/v1/core/sched/utils.py:106 (命中 eos_token_id)
#         vllm/v1/core/sched/utils.py:110 (命中 stop_token_ids_set)
#         vllm/v1/core/sched/utils.py:118 (达到 max_model_len / max_tokens)
#         vllm/v1/core/sched/utils.py:136 (命中 repetition_detection)
#
# 用法:
#   bash /Users/l/klee_code/by_function/llm_infer/offline_inference/run_batch_offlineinference_break_before_stop.sh
#   USE_PDB=0 bash /Users/l/klee_code/by_function/llm_infer/offline_inference/run_batch_offlineinference_break_before_stop.sh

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

STOP_UTILS="$VLLM_DIR/vllm/v1/core/sched/utils.py"

if [ "${USE_PDB:-1}" = "1" ]; then
    exec "$VENV_DIR/bin/python" -c "import pdb, sys; sys.argv = ['pdb'] + sys.argv[1:]; pdb.main()" \
        -c "b $STOP_UTILS:106" \
        -c "b $STOP_UTILS:110" \
        -c "b $STOP_UTILS:118" \
        -c "b $STOP_UTILS:136" \
        -c "continue" \
        "$SCRIPT_DIR/run_batch_offlineinference.py" "$@"
else
    exec "$VENV_DIR/bin/python" "$SCRIPT_DIR/run_batch_offlineinference.py" "$@"
fi
