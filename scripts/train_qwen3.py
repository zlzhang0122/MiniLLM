"""对比同一组保留样本上的基座和适配器结果。"""

import argparse
import json
from pathlib import Path

import torch
import yaml

from minillm import AutoModel
from minillm.training.qwen_run import run
from minillm.evaluation.qwen3 import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/training/qwen3.yaml")
    parser.add_argument("--model")
    parser.add_argument("--output")
    parser.add_argument("--cpt", action="store_true")
    parser.add_argument("--dpo", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int, help="达到全局步数后保存并暂停")
    args = parser.parse_args()
    if args.stop_after is not None and args.stop_after < 1:
        parser.error("--stop-after 必须为正")
    cfg = yaml.safe_load(Path(args.config).read_text())
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(cfg["threads"])
    root = Path(cfg["dataset"])
    out = Path(args.output or cfg["output"])
    exported = (out / "adapter_config.json").exists() or (out / "model.safetensors").exists()
    if exported and not (args.resume and (out / ".exporting").exists()):
        parser.error("输出目录已有模型，请指定新的 --output 目录")
    if args.resume != (out / "latest.pt").exists():
        parser.error("恢复需要 latest.pt，已有断点时请指定 --resume 或新目录")
    out.mkdir(parents=True, exist_ok=True)
    base = args.model or cfg["model"]
    model = AutoModel.from_pretrained(base, device=cfg["device"])
    report = {"config": cfg, "cpt": args.cpt, "dpo": args.dpo, "base": str(base)}

    def score(stage):
        for split in ("validation", "test"):
            key = stage + "_" + split
            report[key] = evaluate(model, root / "sft" / (split + ".jsonl"), cfg["max_new_tokens"])
            print(key, report[key]["answer_loss"], flush=True)
            (out / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))

    if not args.resume:
        score("before")
    if not run(model, report, out, resume=args.resume, stop_after=args.stop_after):
        print("已暂停，使用相同参数加 --resume 恢复", flush=True)
        return
    (out / ".exporting").touch()
    model.save(out)
    best = torch.load(out / "latest.pt", weights_only=True, mmap=True, map_location="cpu")["best"]
    model.load_state_dict(best["weights"], strict=False)
    model.save(out / "best")
    del best, model
    model = AutoModel.from_pretrained(out, device=cfg["device"])
    score("after")
    (out / ".exporting").unlink()


if __name__ == "__main__":
    main()
