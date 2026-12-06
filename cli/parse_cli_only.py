"""只解析 vLLM CLI 参数的最小示例（完全不加载模型、不创建 Engine）。

展示:
  FlexibleArgumentParser + EngineArgs.add_cli_args(parser)
  -> parser.parse_args()
  -> EngineArgs.from_cli_args(ns)
"""

from vllm import EngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser


def main():
    parser = FlexibleArgumentParser()

    # 复用 vLLM 原生的 Engine CLI 参数
    EngineArgs.add_cli_args(parser)

    # 只添加自己的参数
    parser.add_argument("--prompt", default="Hello")
    parser.add_argument("--max-tokens", type=int, default=5)

    ns = parser.parse_args()
    args = vars(ns).copy()

    # 移除不属于 Engine 的参数
    prompt = args.pop("prompt")
    max_tokens = args.pop("max_tokens")

    # 仅构造 EngineArgs 数据对象（不加载模型、不读权重）
    engine_args = EngineArgs.from_cli_args(ns)

    breakpoint()

    print("\nCustom Args:\n" + "-" * 60)
    print(f"prompt     = {prompt!r}")
    print(f"max_tokens = {max_tokens!r}")

    print("\nParsed EngineArgs (关键字段):\n" + "-" * 60)
    for field in (
        "model",
        "dtype",
        "max_model_len",
        "max_num_seqs",
        "tensor_parallel_size",
        "enforce_eager",
    ):
        print(f"{field:22s} = {getattr(engine_args, field)!r}")
    print("-" * 60)
    print(f"Total parsed CLI keys: {len(args)}")


if __name__ == "__main__":
    main()
