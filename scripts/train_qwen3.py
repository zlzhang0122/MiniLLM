"""对比同一组保留样本上的基座和适配器结果。"""

import argparse
import json
import os
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import yaml

from minillm.registry import DEFAULT_REGISTRY, check_registration, register, resolve
from minillm import AutoModel
from minillm.data.incremental import prepare, retention
from minillm.data.snapshots import reference
from minillm.training.qwen_run import run
from minillm.evaluation.qwen3 import evaluate


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/training/qwen3.yaml")
    parser.add_argument("--model")
    parser.add_argument("--output")
    parser.add_argument("--incremental-from", type=Path, help="上一轮最终 LoRA 输出目录")
    parser.add_argument("--incoming", type=Path, help="本轮新增语料目录")
    parser.add_argument("--replay-ratio", type=float, help="每条新增样本对应的历史样本数，默认 0.25")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cpt", action="store_true")
    mode.add_argument("--cpt-only", action="store_true", help="只训练 CPT，保留 SFT 验证和测试")
    parser.add_argument("--dpo", action="store_true")
    parser.add_argument("--tensorboard", action="store_true", help="写入输出目录下的 tensorboard/")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int, help="达到全局步数后保存并暂停")
    parser.add_argument("--register", help="完成后注册最终 LoRA 版本")
    parser.add_argument("--registry", default=DEFAULT_REGISTRY)
    args = parser.parse_args(argv)
    if args.cpt_only and (args.dpo or args.incremental_from):
        parser.error("--cpt-only 不支持 --dpo 或 --incremental-from")
    if args.stop_after is not None and args.stop_after < 1:
        parser.error("--stop-after 必须为正")
    if args.incremental_from:
        if args.model or not args.incoming or not args.output:
            parser.error("增量训练需要 --incoming 和 --output，不能同时指定 --model")
        if args.replay_ratio is None:
            args.replay_ratio = 0.25
        if not 0 <= args.replay_ratio < float("inf"):
            parser.error("--replay-ratio 必须为非负有限数")
    elif args.incoming or args.replay_ratio is not None:
        parser.error("请指定 --incremental-from")
    cfg = yaml.safe_load(Path(args.config).read_text())
    device = cfg["device"]
    distributed = int(os.environ.get("WORLD_SIZE", 1)) > 1
    if distributed:
        cuda = torch.device(device).type == "cuda"
        if cuda:
            local_rank = int(os.environ["LOCAL_RANK"])
            torch.cuda.set_device(local_rank)
            device = f"cuda:{local_rank}"
        dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(hours=1))
    try:
        train(args, cfg, device, parser)
    finally:
        if distributed:
            dist.destroy_process_group()


def train(args, cfg, device, parser):
    primary = not dist.is_initialized() or dist.get_rank() == 0
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(cfg["threads"])
    root = Path(cfg["dataset"])
    out = Path(args.output or cfg["output"])
    exported = (out / "adapter_config.json").exists() or (out / "model.safetensors").exists()
    if exported and not (args.resume and (out / ".exporting").exists()):
        parser.error("输出目录已有模型，请指定新的 --output 目录")
    if args.resume != (out / "latest.pt").exists():
        parser.error("恢复需要 latest.pt，已有断点时请指定 --resume 或新目录")
    if args.register and not cfg["training"]["use_lora"]:
        parser.error("--register 需要 use_lora: true")
    if primary and args.register:
        check_registration(args.register, out, args.registry)
    out.mkdir(parents=True, exist_ok=True)
    # Resolve a mutable alias once for all ranks.
    source = args.incremental_from or args.model or cfg["model"]
    paths = [resolve(source, args.registry) if primary else None]
    if dist.is_initialized():
        dist.broadcast_object_list(paths, src=0)
    base = paths[0]
    report = {"config": cfg, "cpt": args.cpt or args.cpt_only, "cpt_only": args.cpt_only, "dpo": args.dpo, "base": str(base)}

    if args.incremental_from:
        if not cfg["training"]["use_lora"]:
            parser.error("增量训练需要 use_lora: true")
        stages = (["cpt"] if args.cpt else []) + ["sft"] + (["dpo"] if args.dpo else [])
        root = out / "update"
        if primary and not args.resume:
            prepare(base, args.incoming, out, stages, args.replay_ratio, cfg["seed"])
        if dist.is_initialized():
            dist.barrier()
        info = json.loads((root / "manifest.json").read_text())
        if (info["parent"], info["incoming"], info["requested"], info["replay_ratio"]) != (
                str(base), str(args.incoming), stages, args.replay_ratio):
            parser.error("增量参数与快照不一致")
        cfg.update(dataset=str(root), output=str(out))
        report.update(base=str(base), incremental=info)
        if primary:
            print("增量训练样本统计", info["counts"], flush=True)
    else:
        snapshots = [reference(root) if primary else None]
        if dist.is_initialized():
            dist.broadcast_object_list(snapshots, src=0)
        if snapshots[0]:
            report["snapshot"] = snapshots[0]
    model = AutoModel.from_pretrained(base, device=device)

    def score(stage):
        for split in ("validation", "test"):
            key = stage + "_" + split
            report[key] = evaluate(model, root / "sft" / (split + ".jsonl"), cfg["max_new_tokens"])
            print(key, report[key]["answer_loss"], flush=True)
            if key == "after_test" and "incremental" in report:
                report["retention"] = retention(report)
                print("旧测试集变化", report["retention"], flush=True)
            (out / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))

    if primary and not args.resume:
        score("before")
    if dist.is_initialized():
        dist.barrier()
    complete = run(model, report, out, resume=args.resume, stop_after=args.stop_after,
                   tensorboard=args.tensorboard)
    if not primary:
        return
    if not complete:
        print("已暂停，使用相同参数加 --resume 恢复", flush=True)
        return
    (out / ".exporting").touch()
    model.save(out)
    best = torch.load(out / "latest.pt", weights_only=True, mmap=True, map_location="cpu")["best"]
    model.load_state_dict(best["weights"], strict=False)
    model.save(out / "best")
    del best, model
    model = AutoModel.from_pretrained(out, device=device)
    score("after")
    (out / ".exporting").unlink()
    if args.register:
        register(args.register, out, args.registry)
        print("已注册版本", args.register, flush=True)


if __name__ == "__main__":
    main()
