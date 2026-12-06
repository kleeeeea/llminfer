#!/usr/bin/env bash
# 功能: 使用 vllm-main/.venv 运行离线推理脚本 run_batch_offlineinference.py
#       默认开启 VLLM_ENABLE_V1_MULTIPROCESSING=0 (单进程 InprocClient, 可用 pdb 一镜到底单步追踪),
#       默认以 pdb++ 启动并在每次 sampling 之前打断点:
#         standalone_model_runner.py:951 (sampler_output = self.sampler(logits, input_batch))
#
# 用法:
#   bash /Users/l/klee_code/by_function/llm_infer/offline_inference/run_batch_offlineinference_break_before_sampling.sh
#   USE_PDB=0 bash /Users/l/klee_code/by_function/llm_infer/offline_inference/run_batch_offlineinference_break_before_sampling.sh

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

#[1]
# <string>:1
#<module>()
#[2]
# by_function/llm_infer/offline_inference/run_batch_offlineinference.py:40
#<module>()
#       main()
#[3]
# by_function/llm_infer/offline_inference/run_batch_offlineinference.py:28
#main()
#       outputs = llm.generate(prompts, sampling_params)
#[4]
# by_function/llm_infer/vllm-main/vllm/entrypoints/llm.py:497
#LLM.generate()
#       return self._run_completion(
#[5]
# by_function/llm_infer/vllm-main/vllm/entrypoints/common/offline.py:363
#LLM._run_completion()
#       return self._run_engine(use_tqdm=use_tqdm, output_type=output_type)
#[6]
# by_function/llm_infer/vllm-main/vllm/entrypoints/common/offline.py:611
#LLM._run_engine()
#       step_outputs = self.llm_engine.step()
#[7]
# by_function/llm_infer/vllm-main/vllm/v1/engine/llm_engine.py:345
#LLMEngine.step()
#       outputs = self.engine_core.get_output()
#[8]
# by_function/llm_infer/vllm-main/vllm/v1/engine/core_client.py:432
#InprocClient.get_output()
#       outputs, model_executed = self.engine_core.step_fn()
#[9]
# by_function/llm_infer/vllm-main/vllm/v1/engine/core.py:728
#EngineCore.step()
#       model_output = self.model_executor.sample_tokens(grammar_output)
#[10]
# by_function/llm_infer/vllm-main/vllm/v1/executor/uniproc_executor.py:137
#UniProcExecutor.sample_tokens()
#       return self.collective_rpc(
#[11]
# by_function/llm_infer/vllm-main/vllm/v1/executor/uniproc_executor.py:103
#UniProcExecutor.collective_rpc()
#       result = run_method(self.driver_worker, method, args, kwargs)
#[12]
# by_function/llm_infer/vllm-main/vllm/v1/serial_utils.py:508
#run_method()
#       return func(*args, **kwargs)
#[13]
# by_function/llm_infer/vllm-main/.venv/lib/python3.13/site-packages/torch/utils/_contextlib.py:124
#decorate_context()
#       return func(*args, **kwargs)
#[14]
# by_function/llm_infer/vllm-main/vllm/v1/worker/iteration_timing.py:169
#CPUWorker.wrapper()
#       output = sample_tokens(self, *args, **kwargs)
#[15]
# by_function/llm_infer/vllm-main/vllm/v1/worker/gpu_worker.py:1521
#CPUWorker.sample_tokens()
#       return self.model_runner.sample_tokens(grammar_output)
#[16]
# by_function/llm_infer/vllm-main/.venv/lib/python3.13/site-packages/torch/utils/_contextlib.py:124
#decorate_context()
#       return func(*args, **kwargs)
#[17]
# by_function/llm_infer/vllm-main/vllm/v1/worker/cpu/standalone_model_runner.py:1195
#StandaloneCPUModelRunner.sample_tokens()
#       sampler_output, num_sampled, num_rejected = self.sample(
#current > [18] >
# by_function/llm_infer/vllm-main/vllm/v1/worker/cpu/standalone_model_runner.py:951
#StandaloneCPUModelRunner.sample()
#       sampler_output = self.sampler(logits, input_batch)
BP_BEFORE_SAMPLE="$VLLM_DIR/vllm/v1/worker/cpu/standalone_model_runner.py:951"

if [ "${USE_PDB:-1}" = "1" ]; then
    exec "$VENV_DIR/bin/python" -c "import pdb, sys; sys.argv = ['pdb'] + sys.argv[1:]; pdb.main()" \
        -c "b $BP_BEFORE_SAMPLE" \
        -c "continue" \
        "$SCRIPT_DIR/run_batch_offlineinference.py" "$@"
else
    exec "$VENV_DIR/bin/python" "$SCRIPT_DIR/run_batch_offlineinference.py" "$@"
fi
