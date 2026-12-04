#!/usr/bin/env bash
# 功能: 在 macOS (Apple Silicon) 上从本地 vllm-main 源码编译安装 CPU 版 vLLM (幂等, 已安装则跳过)
#       然后启动 vllm serve (Qwen2.5-0.5B-Instruct, FP32, eager) 并发送一条 "Hello" 推理请求验证
# 用法:
#   bash setup_run_hello.sh
# 可选环境变量:
#   REINSTALL=1         强制重新编译安装 vLLM
#   KEEP_SERVER=1       验证完成后保留 vllm serve 在后台运行 (默认测试完自动停止)
#   MODEL=...           模型名称或本地路径 (默认 Qwen/Qwen2.5-0.5B-Instruct)
#   PORT=8000           服务端口 (默认 8000)
#   HF_ENDPOINT=...     若直连 Hugging Face 较慢, 可设为 https://hf-mirror.com

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VLLM_DIR="${VLLM_DIR:-$SCRIPT_DIR/vllm-main}"
VENV_DIR="${VENV_DIR:-$VLLM_DIR/.venv}"

MODEL="${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
PORT="${PORT:-8000}"
DTYPE="${DTYPE:-float32}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-128}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
VLLM_CPU_KVCACHE_SPACE="${VLLM_CPU_KVCACHE_SPACE:-1}"
CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-4}"

REINSTALL="${REINSTALL:-0}"
KEEP_SERVER="${KEEP_SERVER:-0}"

LOG_FILE="${LOG_FILE:-$SCRIPT_DIR/vllm_hello.log}"
SERVER_PID=""

cleanup() {
    if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
        if [ "$KEEP_SERVER" = "1" ]; then
            echo "==> KEEP_SERVER=1, 保留 vllm serve 后台运行 (pid=$SERVER_PID, 日志: $LOG_FILE)"
        else
            echo "==> 停止临时 vllm serve (pid=$SERVER_PID)"
            kill "$SERVER_PID" 2>/dev/null || true
            wait "$SERVER_PID" 2>/dev/null || true
        fi
    fi
}
trap cleanup EXIT INT TERM

# ============ 阶段一: 检查前置依赖 ============
echo "==> 检查前置依赖"
if [ ! -d "$VLLM_DIR" ]; then
    echo "错误: 未找到 vLLM 源码目录: $VLLM_DIR" >&2
    exit 1
fi

for cmd in uv clang++ rustc cargo curl; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo "错误: 未找到命令 '$cmd', 请先安装对应工具链" >&2
        exit 1
    fi
done

# ============ 阶段二: 创建虚拟环境并从源码安装 vLLM (CPU / macOS) ============
if [ ! -x "$VENV_DIR/bin/python" ]; then
    echo "==> 创建 uv 虚拟环境: $VENV_DIR"
    uv venv "$VENV_DIR" --seed
fi

export VIRTUAL_ENV="$VENV_DIR"
export PATH="$VENV_DIR/bin:$PATH"

NEED_INSTALL=0
if [ "$REINSTALL" = "1" ]; then
    NEED_INSTALL=1
elif ! "$VENV_DIR/bin/python" -c "import vllm" >/dev/null 2>&1; then
    NEED_INSTALL=1
fi

if [ "$NEED_INSTALL" = "1" ]; then
    echo "==> 从源码编译安装 vLLM (Apple Silicon CPU)"
    pushd "$VLLM_DIR" >/dev/null

    echo "--> 安装构建依赖 (requirements/build/cpu.txt)"
    uv pip install -r requirements/build/cpu.txt --index-strategy unsafe-best-match

    echo "--> 安装运行依赖 (requirements/cpu.txt)"
    uv pip install -r requirements/cpu.txt --index-strategy unsafe-best-match

    echo "--> 可编辑模式编译安装 vLLM (CMAKE_BUILD_PARALLEL_LEVEL=$CMAKE_BUILD_PARALLEL_LEVEL)"
    CMAKE_BUILD_PARALLEL_LEVEL="$CMAKE_BUILD_PARALLEL_LEVEL" \
        uv pip install -e . --no-build-isolation

    echo "--> 安装调试工具 (debugpy, remote-pdb)"
    uv pip install debugpy remote-pdb

    popd >/dev/null
else
    echo "==> 检测到 vLLM 已安装, 跳过编译 (如需重装请设置 REINSTALL=1)"
fi

echo "==> 验证 Python 环境与 vLLM 导入"
"$VENV_DIR/bin/python" -c "import torch, vllm; print(f'torch={torch.__version__}, vllm={vllm.__version__}')"

# ============ 阶段三: 启动 vllm serve ============
if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "错误: 端口 ${PORT} 已有服务在运行, 请先停止或通过 PORT=... 指定其他端口" >&2
    exit 1
fi

echo "==> 启动 vllm serve (model=$MODEL, dtype=$DTYPE, max_model_len=$MAX_MODEL_LEN, port=$PORT)"
echo "--> 日志文件: $LOG_FILE"

export VLLM_CPU_KVCACHE_SPACE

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

echo "--> 等待服务就绪 (pid=$SERVER_PID, 首次运行需下载模型)..."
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

# ============ 阶段四: 发送 Hello 推理请求 ============
echo "==> 发送 Hello 请求到 http://127.0.0.1:${PORT}/v1/completions"
RESPONSE="$(curl -sf --max-time 120 "http://127.0.0.1:${PORT}/v1/completions" \
    -H "Content-Type: application/json" \
    -d "{
        \"model\": \"${MODEL}\",
        \"prompt\": \"Hello\",
        \"max_tokens\": 16,
        \"temperature\": 0
    }")"

echo "==> 推理返回结果:"
echo "$RESPONSE" | "$VENV_DIR/bin/python" -m json.tool

echo "==> Hello 验证通过 ✅"
