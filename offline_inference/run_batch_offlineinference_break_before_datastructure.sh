#!/usr/bin/env bash
# 参考: by_function/llm_infer/offline_inference/data_structure.md
# 功能: 在 vLLM 核心数据结构从构建到消费/销毁的 8 个关键节点打断点,
#       完整追踪 PromptType -> EngineInput -> EngineCoreRequest -> RequestState & Request
#       -> SchedulerOutput -> EngineCoreOutput -> RequestOutput 的生命周期:
#
#   [阶段一: 创建与入队 (_add_completion_requests)]
#     BP 1. input_processor.py:592     [构建 EngineCoreRequest]  InputProcessor.process_inputs() 返回 EngineCoreRequest
#     BP 2. llm_engine.py:315          [构建 RequestState]       OutputProcessor.add_request() 注册前端输出状态
#     BP 3. core.py:1329               [构建 Scheduler Request]  Request.from_engine_core_request() 转换为可变调度对象
#     BP 4. scheduler.py:3203          [Request 入队]            Scheduler.add_request() 写入 self.requests & self.waiting
#
#   [阶段二: 调度、执行、更新与销毁 (_run_engine)]
#     BP 5. scheduler.py:736           [消费 Request 调度]       Scheduler.schedule() 读取 self.running / self.waiting
#     BP 6. scheduler.py:1795          [构建 SchedulerOutput]    组装本轮执行计划交给 ModelRunner 消费
#     BP 7. scheduler.py:2407          [更新 Request / 构建 EngineCoreOutput] Scheduler.update_from_output()
#     BP 8. output_processor.py:877    [消费 EngineCoreOutput / 构建 RequestOutput] make_request_output() & 完成后销毁 RequestState
#
# 按 c 依次命中的检查建议:
#   [BP 1 - input_processor.py:592]   p request_id, prompt_token_ids, sampling_params
#   [BP 2 - llm_engine.py:315]        p type(request), request.request_id  (可 s 步入看 RequestState.from_new_request)
#   [BP 3 - core.py:1329]             n; p type(req), req.status, req.num_computed_tokens, req.output_token_ids
#   [BP 4 - scheduler.py:3203]        p request.request_id, request.status, len(self.requests), len(self.waiting)
#   [BP 5 - scheduler.py:736]         p len(self.waiting), len(self.running), list(self.requests.keys())
#   [BP 6 - scheduler.py:1795]        p num_scheduled_tokens, total_num_scheduled_tokens, new_reqs_data
#   [BP 7 - scheduler.py:2407]        p model_runner_output.sampled_token_ids, scheduler_output.num_scheduled_tokens
#   [BP 8 - output_processor.py:877]  p req_id, engine_core_output.new_token_ids, finish_reason
#   (想跳过后续 decode 轮次时可随时 `disable 5 6 7 8` 再 `c`)
#
# 用法:
#   bash /Users/l/klee_code/by_function/llm_infer/offline_inference/run_batch_offlineinference_break_before_datastructure.sh
#   NUM_PROMPTS=1 bash /Users/l/klee_code/by_function/llm_infer/offline_inference/run_batch_offlineinference_break_before_datastructure.sh
#   USE_PDB=0 bash /Users/l/klee_code/by_function/llm_infer/offline_inference/run_batch_offlineinference_break_before_datastructure.sh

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

BP_ENGINE_CORE_REQ="$VLLM_DIR/vllm/v1/engine/input_processor.py:592"
BP_REQ_STATE="$VLLM_DIR/vllm/v1/engine/llm_engine.py:315"
BP_SCHED_REQ_CREATE="$VLLM_DIR/vllm/v1/engine/core.py:1329"
BP_SCHED_REQ_ENQUEUE="$VLLM_DIR/vllm/v1/core/sched/scheduler.py:3203"
BP_SCHED_CONSUME="$VLLM_DIR/vllm/v1/core/sched/scheduler.py:736"
BP_SCHED_OUTPUT="$VLLM_DIR/vllm/v1/core/sched/scheduler.py:1795"
BP_SCHED_UPDATE="$VLLM_DIR/vllm/v1/core/sched/scheduler.py:2407"
BP_REQ_OUTPUT="$VLLM_DIR/vllm/v1/engine/output_processor.py:877"

if [ "${USE_PDB:-1}" = "1" ]; then
    exec "$VENV_DIR/bin/python" -c "import pdb, sys; sys.argv = ['pdb'] + sys.argv[1:]; pdb.main()" \
        -c "b $BP_ENGINE_CORE_REQ" \
        -c "b $BP_REQ_STATE" \
        -c "b $BP_SCHED_REQ_CREATE" \
        -c "b $BP_SCHED_REQ_ENQUEUE" \
        -c "b $BP_SCHED_CONSUME" \
        -c "b $BP_SCHED_OUTPUT" \
        -c "b $BP_SCHED_UPDATE" \
        -c "b $BP_REQ_OUTPUT" \
        -c "continue" \
        "$SCRIPT_DIR/run_batch_offlineinference.py" "$@"
else
    exec "$VENV_DIR/bin/python" "$SCRIPT_DIR/run_batch_offlineinference.py" "$@"
fi
