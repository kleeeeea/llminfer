#!/usr/bin/env bash
# 功能: 在 MultiprocExecutor.execute_model() 入口 (即跨进程 RPC 发给 worker_main() 之前)
#       注入 RemotePdb 断点, 方便用 `bt` / `u` 查看 Worker 子进程之前的完整 EngineCore 调用栈
#       (EngineCoreProc -> EngineCore.step -> Scheduler -> MultiprocExecutor.execute_model)。
#       单终端自动后台启动 vllm serve + 等待就绪 + 发请求, 只需再开 1 个终端执行 `nc 127.0.0.1 4444`。
#       退出时自动停服务并 `git checkout` 恢复源码。
#
# 用法 (2 个终端):
#   终端 1: bash /Users/l/klee_code/by_function/llm_infer/debug_mlp_breakbefore_worker_multiprocess.sh
#   终端 2: nc 127.0.0.1 4444
#           (连上后输入 bt / u 看完整 EngineCore 调用栈, p scheduler_output 看调度结果, s 步入 collective_rpc, c 继续)
#
# 可选环境变量:
#   BREAK_WARMUP=0      默认 0 (跳过启动 warmup, 只在发请求时断住); 设为 1 则启动阶段也断
#   PDB_PORT=4444       RemotePdb 监听端口 (默认 4444)
#   PDBRC_PY=...        pdb++ 配置文件路径 (默认 /Users/l/klee_code/shell_common/config/_data/.pdbrc.py)
#   PORT=8000           vLLM HTTP 服务端口 (默认 8000)
#   MODEL=...           模型名或本地路径 (默认 Qwen/Qwen2.5-0.5B-Instruct)
#   PROMPT=Hello        测试 prompt (默认 Hello)
#   MAX_TOKENS=2        生成 token 数 (默认 2)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VLLM_DIR="${VLLM_DIR:-$SCRIPT_DIR/vllm-main}"
VENV_DIR="${VENV_DIR:-$VLLM_DIR/.venv}"
PDB_HOOK_DIR="${PDB_HOOK_DIR:-$SCRIPT_DIR/pdb_hook}"
TARGET_REL="vllm/v1/executor/multiproc_executor.py"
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
BREAK_WARMUP="${BREAK_WARMUP:-0}"
PROMPT="${PROMPT:-Hello}"
MAX_TOKENS="${MAX_TOKENS:-2}"

LOG_FILE="${LOG_FILE:-$SCRIPT_DIR/vllm_debug_before_worker.log}"
ARM_FILE="${TMPDIR:-/tmp}/vllm_debug_before_worker_arm.$$"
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

# ============ 阶段二: 在 MultiprocExecutor.execute_model 入口注入断点 ============
"$VENV_DIR/bin/python" - "$TARGET_FILE" <<'PYEOF'
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
src = path.read_text(encoding="utf-8")

anchor = """    def execute_model(  # type: ignore[override]
        self, scheduler_output: SchedulerOutput, non_block: bool = False
    ) -> ModelRunnerOutput | None | Future[ModelRunnerOutput | None]:
        return self.collective_rpc("""

inject = """    def execute_model(  # type: ignore[override]
        self, scheduler_output: SchedulerOutput, non_block: bool = False
    ) -> ModelRunnerOutput | None | Future[ModelRunnerOutput | None]:
        _arm_file = os.environ.get("DEBUG_BEFORE_WORKER_ARM_FILE", "")
        if not _arm_file or os.path.exists(_arm_file):
            import sys
            from remote_pdb import RemotePdb

            _pdb_host = os.environ.get("DEBUG_BEFORE_WORKER_PDB_HOST", "127.0.0.1")
            _pdb_port = int(os.environ.get("DEBUG_BEFORE_WORKER_PDB_PORT", "4444"))
            print(
                f"\\n[debug_before_worker] >>> 命中 MultiprocExecutor.execute_model\\n"
                f"[debug_before_worker] >>> 请在终端 2 执行: nc {_pdb_host} {_pdb_port}\\n",
                file=sys.stderr,
                flush=True,
            )
            RemotePdb(_pdb_host, _pdb_port).set_trace()
        return self.collective_rpc("""

if anchor not in src:
    raise SystemExit("错误: 未在 multiproc_executor.py 中找到 execute_model 锚点")

path.write_text(src.replace(anchor, inject, 1), encoding="utf-8")
PYEOF
PATCHED=1

echo "==> 已临时修改 $TARGET_FILE (退出脚本时自动 git checkout 恢复)"

rm -f "$ARM_FILE"
if [ "$BREAK_WARMUP" = "1" ]; then
    touch "$ARM_FILE"
fi

# ============ 阶段三: 后台启动 vllm serve 并等待 /health 就绪 ============
export VIRTUAL_ENV="$VENV_DIR"
export PATH="$VENV_DIR/bin:$PATH"
export PYTHONPATH="$PDB_HOOK_DIR${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_CPU_KVCACHE_SPACE
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
export PDBRC_PY
export DEBUG_BEFORE_WORKER_ARM_FILE="$ARM_FILE"
export DEBUG_BEFORE_WORKER_PDB_HOST="$PDB_HOST"
export DEBUG_BEFORE_WORKER_PDB_PORT="$PDB_PORT"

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
==> 服务已就绪，断点已激活 (MultiprocExecutor.execute_model 入口, worker_main 之前)
==> 正在发送请求 (prompt="$PROMPT", max_tokens=$MAX_TOKENS)...

请在另一个终端连接调试器:
    nc $PDB_HOST $PDB_PORT

常用命令: bt(看完整 EngineCore 栈) / u(向上看调度器) / p scheduler_output / s(步入 collective_rpc) / c(继续)
================================================================
EOF

if ! RESPONSE="$(curl -sf --max-time 3600 "http://127.0.0.1:${PORT}/v1/completions" \
    -H "Content-Type: application/json" \
    -d "{
        \"model\": \"${MODEL}\",
        \"prompt\": \"${PROMPT}\",
        \"max_tokens\": ${MAX_TOKENS},
        \"temperature\": 0
    }")"; then
    echo "错误: 请求失败, 日志尾部 ($LOG_FILE):" >&2
    tail -n 30 "$LOG_FILE" >&2
    exit 1
fi

echo "==> 推理返回结果:"
echo "$RESPONSE" | "$VENV_DIR/bin/python" -m json.tool
echo "==> 调试会话完成 ✅"


#[0]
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
