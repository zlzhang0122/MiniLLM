"""Compare SFT from base and full CPT, with matched domain updates and optional general replay."""
import argparse
import gc
import json
import random
from pathlib import Path

import torch

from minillm import AutoModel, Trainer
from minillm.data.builder import key
from minillm.data.incremental import file_digest
from minillm.evaluation.suite import assess_batch, compare, load_suite
from scripts.experiment_flink import answer_loss

ROOT = Path("data/bigdata/sft")
REPLAY = Path("data/general-replay.jsonl")
SUITES = ("flink_holdout_v1", "flink_extra_v1")


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def plan(seed):
    domain = read(ROOT / "train.jsonl")
    replay = read(REPLAY)
    if len(domain) != 25 or len(replay) != 13:
        raise ValueError("需要 25 条领域问答和 13 条通用指令")
    held = read(ROOT / "validation.jsonl") + read(ROOT / "test.jsonl")
    for path in Path("configs/evaluation").glob("flink*.yaml"):
        held.extend(load_suite(path)["cases"])
    seen = {key(r["prompt"]) for r in held}
    for row in domain + replay:
        prompt = key(row["prompt"])
        if not prompt or prompt in seen or not row["response"].strip():
            raise ValueError(f"重复、保留或无效的训练问答 {row['prompt']}")
        seen.add(prompt)
    random.Random(seed).shuffle(domain)
    mixed = [row for i, extra in enumerate(replay) for row in (*domain[2*i:2*i+2], extra)]
    return {"base_sft": domain, "cpt_sft": domain, "cpt_replay": mixed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpt", type=Path, default=Path("outputs/flink-cpt-full"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    seed = 42
    torch.set_num_threads(6)
    groups = plan(seed)
    base = json.loads((args.cpt / "adapter_config.json").read_text())["base_model_name_or_path"]
    suites = {}
    for name in SUITES:
        prior = json.loads(Path(f"reports/cpt-{name}.json").read_text())
        path = Path(prior["suite"])
        if (file_digest(path) != prior["suite_sha256"] or prior["max_new_tokens"] != 64
                or not prior["batch_suite"] or prior["baseline"]["model"] != base
                or prior["candidate"]["model"] != str(args.cpt)):
            raise ValueError("历史报告与本轮模型或评测设置不一致")
        suites[name] = (load_suite(path), prior)
    opts = dict(use_lora=True, epochs=1, rank=8, alpha=16, lr=1e-4)
    report = dict(base=base, cpt=str(args.cpt), cpt_sha256=file_digest(args.cpt / "adapter_model.safetensors"),
                  seed=seed, training=opts, max_new_tokens=64,
                  inputs={str(p): file_digest(p) for p in [*sorted(ROOT.glob("*.jsonl")), REPLAY]},
                  comparisons={name: file_digest(Path(f"reports/cpt-{name}.json")) for name in SUITES},
                  results={})
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in groups.items():
        torch.manual_seed(seed)
        path = args.output / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        batch = 3 if name == "cpt_replay" else 2
        model = AutoModel.from_pretrained(base if name == "base_sft" else args.cpt, device="cpu")
        trainer = Trainer(model)
        loss = trainer.sft(path, batch_size=batch, **opts)
        trainer.save(args.output / name)
        del trainer, model
        gc.collect()
        model = AutoModel.from_pretrained(args.output / name, device="cpu")
        model.eval()
        result = dict(rows=len(rows), batch_size=batch, sha256=file_digest(path), train_loss=loss,
                      answer_loss={s: answer_loss(model, read(ROOT / f"{s}.jsonl")) for s in ("validation", "test")})
        print(name, result["answer_loss"], flush=True)
        for suite, (settings, prior) in suites.items():
            run = assess_batch(model, settings["cases"], 64)
            run["gate"] = compare(run, prior["baseline"], settings["thresholds"])
            result[suite] = run
            print(name, suite, run["scores"], flush=True)
        report["results"][name] = result
        (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        del model
        gc.collect()


if __name__ == "__main__":
    main()
