import os

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

from vllm import EngineArgs, LLM, SamplingParams
from vllm.utils.argparse_utils import FlexibleArgumentParser


def main():
    parser = FlexibleArgumentParser()

    # 复用 vLLM 原生的 Engine CLI 参数
    EngineArgs.add_cli_args(parser)

    # 只添加自己的参数
    parser.add_argument("--prompt", default="Hello")
    parser.add_argument("--max-tokens", type=int, default=5)

    args = vars(parser.parse_args())

    # 移除不属于 Engine 的参数
    prompt = args.pop("prompt")
    max_tokens = args.pop("max_tokens")

    # 直接传给离线 LLM
    llm = LLM(**args)

    breakpoint()

    outputs = llm.generate(
        [prompt],
        SamplingParams(temperature=0, max_tokens=max_tokens),
    )

    print(outputs[0].outputs[0].text)


if __name__ == "__main__":
    main()
