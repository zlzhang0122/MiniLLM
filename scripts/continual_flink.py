"""Five sequential CPU LoRA updates on the original Flink snapshot."""
import argparse
import json
import random
from pathlib import Path

import torch

from minillm import AutoModel, Trainer
from minillm.data.incremental import file_digest
from minillm.data.snapshots import verify
from minillm.evaluation.suite import load_suite
from scripts.experiment_flink import evaluate


def schedule(rows, seed):
    if len(rows) != 25 or len({r["prompt"] for r in rows}) != 25:
        raise ValueError("需要 25 条互异的训练问答")
    rng = random.Random(seed)
    rows = rows.copy()
    rng.shuffle(rows)
    for i in range(0, len(rows), 5):
        old, new = rows[:i], rows[i:i + 5]
        yield old, new, rng.sample(old, 1) if old else []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    seed = 42
    torch.manual_seed(seed)
    torch.set_num_threads(6)
    version = verify(args.dataset)["version"]

    def read(split):
        path = args.dataset / "sft" / f"{split}.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    rounds = list(schedule(read("train"), seed))
    test = read("test")
    suite = Path("configs/evaluation/flink_holdout_v1.yaml")
    cases = load_suite(suite)["cases"]
    opts = dict(use_lora=True, rank=8, alpha=16, lr=1e-4, epochs=1, batch_size=2)
    results = []
    report = dict(model=args.model, dataset=version, seed=seed, training=opts,
                  max_new_tokens=64, suite_sha256=file_digest(suite), results=results)
    args.output.mkdir(parents=True, exist_ok=False)
    model = AutoModel.from_pretrained(args.model, device="cpu")
    groups = {"first": rounds[0][1], "test": test}
    for i in range(len(rounds) + 1):
        result = dict(round=i)
        if i:
            old, new, replay = rounds[i - 1]
            path = args.output / f"round-{i}.jsonl"
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in new + replay))
            trainer = Trainer(model)
            loss = trainer.sft(path, **opts)
            trainer.save(args.output / f"round-{i}")
            result.update(train_loss=loss, sha256=file_digest(path), replay=len(replay))
            groups["new"] = new
            if old:
                groups["old"] = old
        result.update(evaluate(model, groups, cases, report["max_new_tokens"]))
        results.append(result)
        print(i, result["answer_loss"], result["scores"], flush=True)
        temp = args.output / "report.tmp"
        temp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        temp.replace(args.output / "report.json")


if __name__ == "__main__":
    main()
