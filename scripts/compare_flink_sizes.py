"""Compare local Qwen3 checkpoints without project adapters on the three Flink suites."""

import argparse
import gc
import json
from pathlib import Path

import torch

from minillm import AutoModel
from minillm.data.incremental import file_digest
from minillm.evaluation.suite import assess_batch, compare, load_suite
from scripts.compare_flink_sft import ROOT, SUITES, read
from scripts.experiment_flink import answer_loss

TOPICS = (*SUITES, "flink_applied_v1")


PREFIX = "请直接给出最终答案，不复述问题，不写分析过程，不使用 Markdown。若未指定格式，用一句话回答。\n"


def fingerprint(folder):
    if (folder / "adapter_config.json").exists():
        raise ValueError("需要不含 LoRA 的完整模型目录")
    files = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"]
    index = folder / "model.safetensors.index.json"
    if index.exists():
        files.append(index.name)
        files.extend(sorted(set(json.loads(index.read_text())["weight_map"].values())))
    else:
        files.append("model.safetensors")
    return {name: file_digest(folder / name) for name in files}


def evaluate(folder, suites, limit):
    files = fingerprint(folder)
    model = AutoModel.from_pretrained(folder, device="cpu")
    model.eval()
    result = dict(path=str(folder), files=files, parameters=sum(p.numel() for p in model.parameters()),
                  dtype=str(next(model.parameters()).dtype),
                  answer_loss={s: answer_loss(model, read(ROOT / f"{s}.jsonl")) for s in ("validation", "test")})
    print(folder.name, result["answer_loss"], flush=True)
    for name, suite in suites.items():
        result[name] = assess_batch(model, suite["cases"], limit)
        print(folder.name, name, result[name]["scores"], flush=True)
    return result


def run(baseline, candidate, output, concise=False):
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(8)
    paths = {name: Path(f"configs/evaluation/{name}.yaml") for name in TOPICS}
    suites = {name: load_suite(path) for name, path in paths.items()}
    inputs = [*paths.values(), ROOT / "validation.jsonl", ROOT / "test.jsonl"]
    report = dict(max_new_tokens=64, batch_suite=True, threads=8,
                  inputs={str(path): file_digest(path) for path in inputs})
    if concise:
        report["prompt_prefix"] = PREFIX
        for suite in suites.values():
            for case in suite["cases"]:
                case["prompt"] = PREFIX + case["prompt"]
    for role, folder in (("baseline", baseline), ("candidate", candidate)):
        report[role] = evaluate(folder, suites, report["max_new_tokens"])
        gc.collect()
    report["gates"] = {name: compare(report["candidate"][name], report["baseline"][name],
                                     suite["thresholds"]) for name, suite in suites.items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--concise", action="store_true", help="给两边的每道题添加相同的简答指令")
    args = parser.parse_args()
    run(args.baseline, args.candidate, args.output, args.concise)
