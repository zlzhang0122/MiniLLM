"""Reproduce both 0.6B SFT stages on Qwen3-1.7B in an isolated directory."""

import argparse
import gc
import json
from pathlib import Path

import torch

from minillm import AutoModel, Trainer
from minillm.data.incremental import file_digest
from minillm.evaluation.suite import assess_batch, compare, load_suite
from scripts.compare_flink_sft import ROOT, plan as initial_plan, read
from scripts.compare_flink_sizes import TOPICS, fingerprint
from scripts.experiment_flink import answer_loss
from scripts.experiment_flink_420 import plan as incremental_plan
from scripts.prepare_flink_review import prepare

REPORTS = {name: Path(f"reports/flink-{name}-v1.json")
           for name in ("sizes", "sft-comparison", "420-pilot", "applied")}


def inputs(output, prior):
    first, pilot = prior["sft-comparison"], prior["420-pilot"]
    initial = first["results"]["base_sft"]
    prepare(output / "drafts")
    stages = [
        ("initial", initial_plan(first["seed"])["base_sft"], initial["sha256"],
         dict(first["training"], batch_size=initial["batch_size"]), first["seed"], 6),
        ("incremental", incremental_plan(output / "drafts"), pilot["train_sha256"],
         pilot["training"], pilot["seed"], 10),
    ]
    result = {}
    for name, rows, digest, training, seed, threads in stages:
        path = output / f"{name}.jsonl"
        with path.open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        if file_digest(path) != digest:
            raise ValueError(f"Training data changed: {name}")
        result[name] = dict(rows=len(rows), sha256=digest, training=training, seed=seed, threads=threads)
    return result


def fit(parent, output, name, stage):
    torch.set_num_threads(stage["threads"])
    torch.manual_seed(stage["seed"])
    model = AutoModel.from_pretrained(parent, device="cpu")
    trainer = Trainer(model)
    print("Training", name, stage, flush=True)
    stage["train_loss"] = trainer.sft(output / f"{name}.jsonl", **stage["training"])
    trainer.save(output / name)
    stage["adapter_sha256"] = file_digest(output / name / "adapter_model.safetensors")
    stage["trainable"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Saved", name, stage["train_loss"], flush=True)


def evaluate(output, prior, report, stage):
    model = AutoModel.from_pretrained(output / stage, device="cpu")
    model.eval()
    scores = {}
    scores["answer_loss"] = {s: answer_loss(model, read(ROOT / f"{s}.jsonl")) for s in ("validation", "test")}
    print(stage, "answer loss", scores["answer_loss"], flush=True)
    for name in TOPICS:
        suite = load_suite(Path(f"configs/evaluation/{name}.yaml"))
        if name == TOPICS[-1]:
            small = prior["applied"]["baseline" if stage == "initial" else "candidate"]
        else:
            small = prior["420-pilot"]["before" if stage == "initial" else "after"][name]
        result = assess_batch(model, suite["cases"], report["max_new_tokens"])
        result["vs_tuned_06b"] = compare(result, small, suite["thresholds"])
        result["vs_original_17b"] = compare(result, prior["sizes"]["candidate"][name], suite["thresholds"])
        scores[name] = result
        print(stage, name, result["scores"], flush=True)
    return scores


def verify_comparison(prior, files):
    sizes, pilot, applied = prior["sizes"], prior["420-pilot"], prior["applied"]
    if (not sizes["batch_suite"] or not applied["batch_suite"]
            or sizes["max_new_tokens"] != applied["max_new_tokens"]
            or sizes["max_new_tokens"] != pilot["max_new_tokens"]):
        raise ValueError("Inconsistent decoding settings")
    if applied["baseline"]["model"] != pilot["parent"]:
        raise ValueError("Inconsistent initial adapter")
    for name in TOPICS:
        path = f"configs/evaluation/{name}.yaml"
        digest = applied["suite_sha256"] if name == TOPICS[-1] else pilot["inputs"][path]
        if digest != sizes["inputs"][path]:
            raise ValueError(f"Mismatched suite: {name}")
    if files != sizes["candidate"]["files"]:
        raise ValueError("Expected the Qwen3-1.7B checkpoint from the size comparison")
    for path, digest in sizes["inputs"].items():
        if file_digest(Path(path)) != digest:
            raise ValueError(f"Evaluation input changed: {path}")


def run(base, output):
    prior = {k: json.loads(p.read_text()) for k, p in REPORTS.items()}
    files = fingerprint(base)
    verify_comparison(prior, files)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(experimental=True, base=str(base), files=files, pending=prior["420-pilot"]["pending"],
                  references={k: file_digest(p) for k, p in REPORTS.items()},
                  max_new_tokens=prior["sizes"]["max_new_tokens"], batch_suite=True, stages=inputs(output, prior))
    parent = base
    for name, stage in report["stages"].items():
        fit(parent, output, name, stage)
        gc.collect()
        parent = output / name
        (output / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    for stage in report["stages"]:
        torch.set_num_threads(report["stages"][stage]["threads"])
        report["stages"][stage]["evaluation"] = evaluate(output, prior, report, stage)
        gc.collect()
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.base, args.output)
