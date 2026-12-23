"""对同一组输入比较贪心解码结果、吞吐量和缓存容量。"""

import argparse
from time import perf_counter

import torch

from minillm import LLM


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", nargs="?", default="outputs/my-model")
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    prompts = ["Flink Checkpoint 的工作原理是什么？", "介绍 Kafka"]
    llm = LLM(args.model, block_size=8, num_blocks=64, enable_prefix_caching=True)
    llm.generate("warmup", max_tokens=1, use_cache=False)
    reference = None
    for label, enabled in (("full", False), ("cache", True), ("prefix", True)):
        before = llm.engine.block_manager.hits
        start = perf_counter()
        outputs = llm.generate(prompts, max_tokens=args.tokens, use_cache=enabled)
        elapsed = perf_counter() - start
        if reference is not None and outputs != reference:
            raise RuntimeError(f"{label} 与全量计算结果不一致")
        reference = outputs
        count = sum(len(o.token_ids) for o in outputs)
        hits = llm.engine.block_manager.hits - before
        print(f"{label}  {count} tokens  {count/elapsed:.2f} tokens/s  prefix_hits={hits}")
    cache = llm.engine.runner.cache.storage
    if cache is not None:
        print(f"KV pool {cache.nbytes / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
