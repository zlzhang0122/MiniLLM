"""Compare two Qwen models on the same domain and general skill suite."""

import argparse
import json
from pathlib import Path

import torch

from minillm import AutoModel
from minillm.data.incremental import file_digest
from minillm.evaluation.suite import api_review, assess, assess_batch, compare, load_suite
from minillm.registry import DEFAULT_REGISTRY, resolve, switch


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="候选模型路径或 @版本名")
    parser.add_argument("--baseline", required=True, help="对照模型路径或 @版本名")
    parser.add_argument("--suite", type=Path, default=Path("configs/evaluation/flink.yaml"))
    parser.add_argument("--registry", default=DEFAULT_REGISTRY)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--batch-suite", action="store_true", help="将小题集一次送入 Qwen 批量生成")
    parser.add_argument("--gate", action="store_true", help="未达标时写出报告并返回退出码 1")
    parser.add_argument("--activate-on-pass", action="store_true",
                        help="对比 @active，达标后激活指定注册版本，未达标返回退出码 1")
    args = parser.parse_args(argv)
    if args.activate_on_pass and (args.baseline != "@active" or not args.model.startswith("@")
                                  or args.model == "@active"):
        parser.error("--activate-on-pass 需要指定 @候选版本 和 --baseline @active")
    if args.max_new_tokens < 1 or args.output.exists():
        parser.error("生成长度须为正，报告请使用新文件名")
    suite = load_suite(args.suite)
    torch.set_num_threads(6)
    report = dict(suite=str(args.suite), suite_sha256=file_digest(args.suite),
                  max_new_tokens=args.max_new_tokens, thresholds=suite["thresholds"])
    evaluate = assess_batch if args.batch_suite else assess
    if args.batch_suite:
        report["batch_suite"] = True
    for role, name in (("baseline", args.baseline), ("candidate", args.model)):
        path = resolve(name, args.registry)
        if args.activate_on_pass and role == "candidate" and path == report["baseline"]["path"]:
            parser.error("候选版本已经激活")
        model = AutoModel.from_pretrained(path, device=args.device)
        result = evaluate(model, suite["cases"], args.max_new_tokens)
        report[role] = dict(model=name, path=path, api_review=api_review(result["examples"]), **result)
        print(role, result["scores"], flush=True)
        del model
    gate = compare(report["candidate"], report["baseline"], suite["thresholds"])
    report["gate"] = gate
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print("质量门槛", gate, flush=True)
    if (args.gate or args.activate_on_pass) and not gate["passed"]:
        raise SystemExit(1)
    if args.activate_on_pass:
        name = switch(args.model[1:], args.registry, expected_active_path=report["baseline"]["path"],
                      expected_candidate_path=report["candidate"]["path"])
        print("已激活", name)


if __name__ == "__main__":
    main()
