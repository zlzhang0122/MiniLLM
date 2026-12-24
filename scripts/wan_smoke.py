"""Single-GPU Wan smoke run with separate processes to release VRAM between stages."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument("--allow-cpu", action="store_true", help="for tiny offline test models")
    parser.add_argument("--size", type=int, default=256)
    args = parser.parse_args()
    if args.size <= 0 or args.size % 16:
        parser.error("size must be a positive multiple of 16")
    if not torch.cuda.is_available() and not args.allow_cpu:
        parser.error("CUDA unavailable, install CUDA PyTorch on a GPU host")
    if not (args.model / "model_index.json").is_file() or args.limit < 1:
        parser.error("expected a local Wan Diffusers model and positive clip limit")
    manifest = args.dataset / "train.jsonl"
    rows = []
    with manifest.open(encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            row["video"] = str((manifest.parent / row["video"]).resolve(strict=True))
            rows.append(row)
            if len(rows) == args.limit:
                break
    if not rows:
        parser.error("empty training manifest")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    subset = out / "subset.jsonl"
    subset.write_text("".join(json.dumps(row) + "\n" for row in rows))
    cache, run = out / "cache", out / "adapter"
    sampling = ["--height", str(args.size), "--width", str(args.size),
                "--frames", str(rows[0]["frames"]), "--fps", str(rows[0]["fps"])]

    def launch(module, *options):
        subprocess.run([sys.executable, "-m", "minivideo." + module, args.model, *options], check=True)

    device = torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
    print(device, flush=True)
    launch("wan", cache, "--manifest", subset, *sampling)
    for steps, extra in [("5", []), ("10", ["--resume"])]:
        launch("wan_lora", cache, run, "--steps", steps, "--save-every", "5",
               "--gradient-checkpointing", "--tensorboard", *extra)
    metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    if [m["step"] for m in metrics] != list(range(1, 11)):
        raise RuntimeError("unexpected optimizer steps after resume")
    for name, adapter in [("base", []), ("tuned", ["--adapter", run])]:
        launch("wan", out / f"{name}.mp4", "--prompt", args.prompt, "--seed", "42",
               *sampling, *adapter)
    report = dict(device=device, steps=len(metrics), prompt=args.prompt,
                  peak_training_mb=max((m["peak_allocated_mb"] for m in metrics
                                        if "peak_allocated_mb" in m), default=None))
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")


if __name__ == "__main__":
    main()
