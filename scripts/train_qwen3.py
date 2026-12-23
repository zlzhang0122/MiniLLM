"""对比同一组保留样本上的基座和适配器结果。"""

import argparse
import json
from pathlib import Path

import torch
import yaml

from minillm import AutoModel, Trainer
from minillm.evaluation.qwen3 import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/training/qwen3.yaml")
    parser.add_argument("--model")
    parser.add_argument("--output")
    parser.add_argument("--cpt", action="store_true")
    parser.add_argument("--dpo", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(cfg["threads"])
    root = Path(cfg["dataset"])
    out = Path(args.output or cfg["output"])
    if (out / "adapter_config.json").exists() or (out / "model.safetensors").exists():
        parser.error("输出目录已有模型，请指定新的 --output 目录")
    out.mkdir(parents=True, exist_ok=True)
    base = args.model or cfg["model"]
    model = AutoModel.from_pretrained(base, device=cfg["device"])
    trainer = Trainer(model)
    report = {"config": cfg, "cpt": args.cpt, "dpo": args.dpo, "base": str(base)}

    def score(stage):
        for split in ("validation", "test"):
            key = stage + "_" + split
            report[key] = evaluate(model, root / "sft" / (split + ".jsonl"), cfg["max_new_tokens"])
            print(key, report[key]["answer_loss"], flush=True)
            (out / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))

    score("before")
    if args.cpt:
        report["cpt_loss"] = trainer.pretrain(root / "cpt/train.jsonl", **cfg["training"])
    report["train_loss"] = trainer.sft(root / "sft/train.jsonl", **cfg["training"])
    print("train_loss", report["train_loss"], flush=True)
    if args.dpo:
        report["dpo_loss"] = trainer.dpo(root / "dpo/train.jsonl")
    trainer.save(out)
    del trainer, model
    model = AutoModel.from_pretrained(out, device=cfg["device"])
    score("after")


if __name__ == "__main__":
    main()
