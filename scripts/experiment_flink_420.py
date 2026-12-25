"""Isolated LoRA experiment on pinned pending drafts. Never registers an adapter."""

import argparse
import gc
import json
import random
from pathlib import Path

import torch

from minillm import AutoModel, Trainer
from minillm.data.builder import key
from minillm.data.incremental import file_digest
from minillm.data.review import FIELDS, read_table
from minillm.evaluation.suite import assess_batch, compare, load_suite
from scripts.compare_flink_sft import REPLAY, ROOT, SUITES, read
from scripts.experiment_flink import answer_loss
from scripts.prepare_flink_review import BATCHES, prepare

COVERAGE = Path("reports/flink-review-coverage.json")
SEED = 42


def plan(folder):
    coverage = json.loads(COVERAGE.read_text(encoding="utf-8"))
    rows = []
    for name in BATCHES:
        path = folder / f"{name}.tsv"
        if file_digest(path) != coverage[name]["table_sha256"]:
            raise ValueError(f"审核表与实验版本不一致 {name}")
        for row in read_table(path, FIELDS):
            if row["status"] != "pending" or row["reviewer"]:
                raise ValueError("仅支持固定版本待审稿")
            rows.append(row)
    if len(rows) != 420:
        raise ValueError("需要 420 条候选")
    rows.extend(read(ROOT / "train.jsonl"))
    rows.extend(read(REPLAY))
    held = read(ROOT / "validation.jsonl") + read(ROOT / "test.jsonl")
    held_sources = {row["source"] for row in held}
    for path in Path("configs/evaluation").glob("flink*.yaml"):
        held.extend(load_suite(path)["cases"])
    seen = {key(row["prompt"]) for row in held}
    for row in rows:
        prompt = key(row["prompt"])
        if row.get("source") in held_sources:
            raise ValueError(f"来源与保留集重合 {row['source']}")
        if not prompt or prompt in seen or not row["response"].strip():
            raise ValueError(f"无效、重复或保留问题 {row['prompt']}")
        seen.add(prompt)
    random.Random(SEED).shuffle(rows)
    return rows


def run(parent, output):
    output.mkdir(parents=True, exist_ok=False)
    prepare(output / "drafts")
    rows = plan(output / "drafts")
    path = output / "pending-experiment.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    torch.set_num_threads(10)
    torch.manual_seed(SEED)
    opts = dict(use_lora=True, rank=8, alpha=16, batch_size=8, epochs=1, lr=1e-4)
    suites = {n: Path(f"configs/evaluation/{n}.yaml") for n in SUITES}
    inputs = [COVERAGE, REPLAY, *sorted(ROOT.glob("*.jsonl")), *suites.values(),
              parent / "adapter_model.safetensors", parent / "adapter_config.json"]
    report = dict(experimental=True, pending=420, rows=len(rows), seed=SEED, training=opts,
                  parent=str(parent), max_new_tokens=64, train_sha256=file_digest(path),
                  inputs={str(p): file_digest(p) for p in inputs})
    model = AutoModel.from_pretrained(parent, device="cpu")
    trainer = Trainer(model)
    print("Training", len(rows), flush=True)
    report["train_loss"] = trainer.sft(path, **opts)
    trainer.save(output / "experimental-adapter")
    del trainer, model
    gc.collect()
    report["adapter_sha256"] = file_digest(output / "experimental-adapter/adapter_model.safetensors")
    for label, folder in (("before", parent), ("after", output / "experimental-adapter")):
        model = AutoModel.from_pretrained(folder, device="cpu")
        model.eval()
        result = dict(answer_loss={s: answer_loss(model, read(ROOT / f"{s}.jsonl"))
                                   for s in ("validation", "test")})
        print(label, result, flush=True)
        for name, suite_path in suites.items():
            settings = load_suite(suite_path)
            scores = assess_batch(model, settings["cases"], report["max_new_tokens"])
            if label == "after":
                scores["gate"] = compare(scores, report["before"][name], settings["thresholds"])
            result[name] = scores
            print(label, name, scores["scores"], flush=True)
        report[label] = result
        (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
        del model
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=Path("outputs/flink-sft-comparison-v1/base_sft"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.parent, args.output)
