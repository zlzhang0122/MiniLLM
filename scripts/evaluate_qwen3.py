"""单独评测基座或已经保存的适配器。"""

import argparse
import json

import torch

from minillm.registry import DEFAULT_REGISTRY, resolve
from minillm import AutoModel
from minillm.evaluation.qwen3 import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--base-model")
    parser.add_argument("--data", default="data/bigdata/sft/test.jsonl")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--registry", default=DEFAULT_REGISTRY)
    args = parser.parse_args()
    args.model = resolve(args.model, args.registry)
    torch.set_num_threads(6)
    model = AutoModel.from_pretrained(args.model, device=args.device, base_model=args.base_model)
    print(json.dumps(evaluate(model, args.data, args.max_new_tokens), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
