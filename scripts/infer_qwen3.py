"""从本地适配器或基座模型流式回答单个问题。"""

import argparse

import torch

from minillm.registry import DEFAULT_REGISTRY, resolve
from minillm import LLM


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--model", default="outputs/qwen3-bigdata")
    parser.add_argument("--base-model")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--registry", default=DEFAULT_REGISTRY)
    args = parser.parse_args()
    args.model = resolve(args.model, args.registry)
    torch.set_num_threads(6)
    llm = LLM(args.model, device=args.device, base_model=args.base_model)
    for piece in llm.stream(args.question, max_new_tokens=args.max_new_tokens):
        print(piece, end="", flush=True)
    print()


if __name__ == "__main__":
    main()
