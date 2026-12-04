#!/usr/bin/env bash
# see /Users/l/klee_code/by_function/llm_infer/debug_instruction.md
# 功能: 单终端自动完成 vllm serve 后台启动 + 等待就绪 + 发送 Hello 请求 (仿照 setup_run_hello.sh),
#       你只需再开 1 个终端执行 `nc 127.0.0.1 4444` 即可调试 (共 2 个终端)。
#       默认在 /health 就绪后才激活断点, 自动跳过启动 warmup 阶段; 退出时自动停服务并 `git checkout` 恢复源码。
#
# 用法 (2 个终端):
#   终端 1: bash /Users/l/klee_code/by_function/llm_infer/debug_mlp.sh
#   终端 2: nc 127.0.0.1 4444
#           (连上后输入 s 步入 vLLM 原始 forward, l=longlist, st=sticky, c=继续)
#
# 可选环境变量:
#   DEBUG_LAYER=0       只在第 0 层 MLP 断住 (默认 0; 设为 all 则每层都断)
#   BREAK_WARMUP=0      默认 0 (跳过启动 warmup, 只在发请求时断住); 设为 1 则启动阶段也断
#   PDB_PORT=4444       RemotePdb 监听端口 (默认 4444)
#   PDBRC_PY=...        pdb++ 配置文件路径 (默认 /Users/l/klee_code/shell_common/config/_data/.pdbrc.py)
#   PORT=8000           vLLM HTTP 服务端口 (默认 8000)
#   MODEL=...           模型名或本地路径 (默认 Qwen/Qwen2.5-0.5B-Instruct)
#   PROMPT=Hello        测试 prompt (默认 Hello)
#   MAX_TOKENS=2        生成 token 数 (默认 2, 方便分别观察 prefill 和 decode)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VLLM_DIR="${VLLM_DIR:-$SCRIPT_DIR/vllm-main}"
VENV_DIR="${VENV_DIR:-$VLLM_DIR/.venv}"
PDB_HOOK_DIR="${PDB_HOOK_DIR:-$SCRIPT_DIR/pdb_hook}"
TARGET_REL="vllm/model_executor/models/transformers/fusers/glu.py"
TARGET_FILE="$VLLM_DIR/$TARGET_REL"

MODEL="${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
PORT="${PORT:-8000}"
DTYPE="${DTYPE:-float32}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-128}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
VLLM_CPU_KVCACHE_SPACE="${VLLM_CPU_KVCACHE_SPACE:-1}"

PDB_HOST="${PDB_HOST:-127.0.0.1}"
PDB_PORT="${PDB_PORT:-4444}"
PDBRC_PY="${PDBRC_PY:-/Users/l/klee_code/shell_common/config/_data/.pdbrc.py}"
DEBUG_LAYER="${DEBUG_LAYER:-0}"
BREAK_WARMUP="${BREAK_WARMUP:-0}"
PROMPT="${PROMPT:-Hello}"
MAX_TOKENS="${MAX_TOKENS:-2}"

LOG_FILE="${LOG_FILE:-$SCRIPT_DIR/vllm_debug_mlp.log}"
ARM_FILE="${TMPDIR:-/tmp}/vllm_debug_mlp_arm.$$"
SERVER_PID=""
PATCHED=0

# ============ 退出时自动停服务 + 清理临时文件 + git checkout 恢复源码 ============
cleanup() {
    rm -f "$ARM_FILE"
    if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
        echo ""
        echo "==> 停止 vllm serve (pid=$SERVER_PID)"
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
    if [ "$PATCHED" = "1" ]; then
        echo "==> 恢复源码: git -C $VLLM_DIR checkout -- $TARGET_REL"
        git -C "$VLLM_DIR" checkout -- "$TARGET_REL"
    fi
}
trap cleanup EXIT INT TERM

# ============ 阶段一: 检查环境 ============
if [ ! -x "$VENV_DIR/bin/vllm" ]; then
    echo "错误: 未找到 $VENV_DIR/bin/vllm, 请先运行 setup_run_hello.sh 完成安装" >&2
    exit 1
fi

if [ ! -f "$TARGET_FILE" ]; then
    echo "错误: 未找到目标文件 $TARGET_FILE" >&2
    exit 1
fi

if ! git -C "$VLLM_DIR" diff --quiet -- "$TARGET_REL"; then
    echo "错误: $TARGET_REL 存在未提交改动, 请先检查或手动 git checkout 后再运行" >&2
    exit 1
fi

if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "错误: 端口 ${PORT} 已有服务在运行, 请先停止或通过 PORT=... 指定其他端口" >&2
    exit 1
fi

if ! "$VENV_DIR/bin/python" -c "import remote_pdb" >/dev/null 2>&1; then
    echo "==> 安装 remote-pdb"
    VIRTUAL_ENV="$VENV_DIR" uv pip install remote-pdb
fi

if ! "$VENV_DIR/bin/python" -c "import pdb; assert hasattr(pdb, 'DefaultConfig')" >/dev/null 2>&1; then
    echo "==> 安装 pdbpp (pdb++ 语法高亮与 sticky 模式)"
    VIRTUAL_ENV="$VENV_DIR" uv pip install pdbpp
fi

# ============ 阶段二: 在 vllm-main 的 glu.py 中注入极简入口断点 ============
cat >> "$TARGET_FILE" <<'PYEOF'

    def fuse(
        self, module: nn.Module, prefix: str, vllm_config: "VllmConfig"
    ) -> nn.Module:
        fused_mod = super().fuse(module, prefix, vllm_config)
        import os
        import sys

        target_layer = os.environ.get("DEBUG_MLP_LAYER", "0")
        if target_layer != "all" and f".layers.{target_layer}." not in f".{prefix}.":
            return fused_mod

        arm_file = os.environ.get("DEBUG_MLP_ARM_FILE", "")
        pdb_host = os.environ.get("DEBUG_MLP_PDB_HOST", "127.0.0.1")
        pdb_port = int(os.environ.get("DEBUG_MLP_PDB_PORT", "4444"))
        orig_forward = fused_mod.forward
        state = {"hits": 0}

        def debug_mlp_forward(*args, **kwargs):
            if not arm_file or os.path.exists(arm_file):
                state["hits"] += 1
                from remote_pdb import RemotePdb

                print(
                    f"\n[debug_mlp] >>> 命中 {prefix} (第 {state['hits']} 次断点)\n"
                    f"[debug_mlp] >>> 请在终端 2 执行: nc {pdb_host} {pdb_port}\n",
                    file=sys.stderr,
                    flush=True,
                )
                RemotePdb(pdb_host, pdb_port).set_trace()
            return orig_forward(*args, **kwargs)

        fused_mod.forward = debug_mlp_forward
        print(
            f"[debug_mlp] 已在 {prefix} 挂载 RemotePdb 断点 (port={pdb_port})",
            file=sys.stderr,
            flush=True,
        )
        return fused_mod
PYEOF
PATCHED=1

echo "==> 已临时修改 $TARGET_FILE (退出脚本时自动 git checkout 恢复)"

# 若希望 warmup 阶段也断住, 提前激活断点标志
rm -f "$ARM_FILE"
if [ "$BREAK_WARMUP" = "1" ]; then
    touch "$ARM_FILE"
fi

# ============ 阶段三: 后台启动 vllm serve 并等待 /health 就绪 ============
export VIRTUAL_ENV="$VENV_DIR"
export PATH="$VENV_DIR/bin:$PATH"
export PYTHONPATH="$PDB_HOOK_DIR${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_CPU_KVCACHE_SPACE
export PDBRC_PY
export DEBUG_MLP_LAYER="$DEBUG_LAYER"
export DEBUG_MLP_ARM_FILE="$ARM_FILE"
export DEBUG_MLP_PDB_HOST="$PDB_HOST"
export DEBUG_MLP_PDB_PORT="$PDB_PORT"

echo "==> 后台启动 vllm serve (model=$MODEL, port=$PORT, 日志: $LOG_FILE)"
"$VENV_DIR/bin/vllm" serve "$MODEL" \
    --host 127.0.0.1 \
    --port "$PORT" \
    --dtype "$DTYPE" \
    --max-model-len "$MAX_MODEL_LEN" \
    --max-num-seqs "$MAX_NUM_SEQS" \
    --tensor-parallel-size 1 \
    --enforce-eager \
    >"$LOG_FILE" 2>&1 &
SERVER_PID=$!

echo "--> 等待服务就绪 (pid=$SERVER_PID)..."
if [ "$BREAK_WARMUP" = "1" ]; then
    echo "--> BREAK_WARMUP=1: 若启动阶段触发断点, 请在另一个终端执行: nc $PDB_HOST $PDB_PORT"
fi

MAX_WAIT_ITERS=180
for i in $(seq 1 "$MAX_WAIT_ITERS"); do
    if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
        echo "--> 服务已就绪 (耗时约 $((i * 2)) 秒)"
        break
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "错误: vllm serve 进程已提前退出, 日志尾部:" >&2
        tail -n 40 "$LOG_FILE" >&2
        exit 1
    fi
    if [ "$i" -eq "$MAX_WAIT_ITERS" ]; then
        echo "错误: 等待超时 ($((MAX_WAIT_ITERS * 2)) 秒), 日志尾部:" >&2
        tail -n 40 "$LOG_FILE" >&2
        exit 1
    fi
    sleep 2
done

# ============ 阶段四: 激活断点并发送请求 ============
touch "$ARM_FILE"

cat <<EOF
================================================================
==> 服务已就绪，断点已激活 (Layer $DEBUG_LAYER MLP)
==> 正在发送请求 (prompt="$PROMPT", max_tokens=$MAX_TOKENS)...

请在另一个终端连接调试器:
    nc $PDB_HOST $PDB_PORT

常用命令: s(步入原始 forward) / n(单步) / l(源码) / st(sticky) / c(继续)
================================================================
EOF

RESPONSE="$(curl -sf --max-time 3600 "http://127.0.0.1:${PORT}/v1/completions" \
    -H "Content-Type: application/json" \
    -d "{
        \"model\": \"${MODEL}\",
        \"prompt\": \"${PROMPT}\",
        \"max_tokens\": ${MAX_TOKENS},
        \"temperature\": 0
    }")"

echo "==> 推理返回结果:"
echo "$RESPONSE" | "$VENV_DIR/bin/python" -m json.tool
echo "==> 调试会话完成 ✅"

#
# <string>:1
#<module>()
#[1]
# /Users/l/.local/share/uv/python/cpython-3.13.15-macos-aarch64-none/lib/python3.13/multiprocessing/spawn.py:122
#spawn_main()
#       exitcode = _main(fd, parent_sentinel)
#[2]
# /Users/l/.local/share/uv/python/cpython-3.13.15-macos-aarch64-none/lib/python3.13/multiprocessing/spawn.py:135
#SpawnProcess._main()
#       return self._bootstrap(parent_sentinel)
#[3]
# /Users/l/.local/share/uv/python/cpython-3.13.15-macos-aarch64-none/lib/python3.13/multiprocessing/process.py:313
#SpawnProcess._bootstrap()
#       self.run()
#[4]
# /Users/l/.local/share/uv/python/cpython-3.13.15-macos-aarch64-none/lib/python3.13/multiprocessing/process.py:108
#SpawnProcess.run()
#       self._target(*self._args, **self._kwargs)
#[5]
# by_function/llm_infer/vllm-main/vllm/v1/engine/core.py:1794
#run_engine_core()
#       engine_core.run_busy_loop()
#[6]
# by_function/llm_infer/vllm-main/vllm/v1/fault_tolerance/engine_core_sentinel.py:568
#EngineCoreProc.run_with_fault_tolerance()
#       busy_loop_func(self)
#[7]
# by_function/llm_infer/vllm-main/vllm/v1/engine/core.py:1868
#EngineCoreProc.run_busy_loop()
#       self._process_engine_step()
#[8]
# by_function/llm_infer/vllm-main/vllm/v1/engine/core.py:1933
#EngineCoreProc._process_engine_step()
#       outputs, model_executed = self.step_fn()
#[9]
# by_function/llm_infer/vllm-main/vllm/v1/engine/core.py:723
#EngineCoreProc.step()
#       future = self.model_executor.execute_model(scheduler_output, non_block=True)
#current > [10] >
# by_function/llm_infer/vllm-main/vllm/v1/executor/multiproc_executor.py:453
#MultiprocExecutor.execute_model()
#       RemotePdb(_pdb_host, _pdb_port).set_trace()
