"""Run a single local Qwen LoRA update against a pinned active version."""

import argparse
import json
import os
import shutil
from pathlib import Path

import yaml

from minillm.data.builder import key
from minillm.data.incremental import file_digest, training_rows
from minillm.data.snapshots import create
from minillm.evaluation.suite import load_suite
from minillm.registry import DEFAULT_REGISTRY, active, check_registration, checked_path, database, switch

if __package__:
    from . import benchmark_qwen3, train_qwen3
else:
    import benchmark_qwen3
    import train_qwen3


def validate_inputs(snapshot, suite, stages):
    prompts = {key(case["prompt"]) for case in suite["cases"]}
    for stage in stages:
        if not (snapshot / stage).exists():
            continue
        for fields, line in training_rows(snapshot, stage):
            if "prompt" in fields and key(fields["prompt"]) in prompts:
                raise ValueError(f"{stage} 新增问题与评测题重合")
            row = json.loads(line)
            if "status" in row and row["status"] != "approved":
                raise ValueError(f"{stage} 包含未通过审核的样本")


def run(args):
    root = args.output.resolve()
    registry = str(args.registry.resolve())
    model = root / "model"
    if root.is_relative_to(args.incoming.resolve()):
        raise ValueError("输出目录必须在新增数据目录外")
    check_registration(args.name, model, registry)
    with database(registry) as db:
        parent = active(db)
        baseline = checked_path(db, parent)
    root.mkdir(parents=True, exist_ok=False)
    state = dict(candidate=args.name, parent=parent, baseline=baseline, registry=registry,
                 activate_on_pass=args.activate_on_pass)

    def record(status):
        state["status"] = status
        tmp = root / "pipeline.tmp"
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(root / "pipeline.json")

    try:
        record("preparing")
        config, suite = root / "training.yaml", root / "suite.yaml"
        shutil.copyfile(args.config, config)
        shutil.copyfile(args.suite, suite)
        state["suite_sha256"] = file_digest(suite)
        cases = load_suite(suite)
        device = yaml.safe_load(config.read_text(encoding="utf-8"))["device"]
        snapshot = root / "incoming"
        state["incoming_version"] = create(args.incoming, snapshot)["version"]
        stages = ["sft"] + [s for s in ("cpt", "dpo") if getattr(args, s)]
        validate_inputs(snapshot, cases, stages)
        record("training")
        train_qwen3.main(["--config", str(config), "--incremental-from", "@" + parent,
                          "--incoming", str(snapshot), "--output", str(model),
                          "--registry", registry, "--register", args.name,
                          "--replay-ratio", str(args.replay_ratio),
                          *["--" + stage for stage in stages if stage != "sft"]])
        record("evaluating")
        report = root / "benchmark.json"
        benchmark_qwen3.main(["@" + args.name, "--baseline", "@" + parent,
                              "--suite", str(suite), "--registry", registry, "--device", device,
                              "--max-new-tokens", str(args.max_new_tokens), "--output", str(report)])
        result = json.loads(report.read_text(encoding="utf-8"))
        if result["suite_sha256"] != state["suite_sha256"] or result["baseline"]["path"] != baseline:
            raise ValueError("评测题集或基线已发生变化")
        state["gate"] = result["gate"]
        if not state["gate"]["passed"]:
            record("rejected")
            return 1
        if args.activate_on_pass:
            record("activating")
            switch(args.name, registry, expected_active_path=baseline)
            record("activated")
        else:
            record("passed")
        return 0
    except (Exception, SystemExit) as error:
        state.update(failed_stage=state.get("status"), error=str(error))
        record("failed")
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="新注册版本名")
    parser.add_argument("--incoming", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--registry", type=Path, default=Path(DEFAULT_REGISTRY))
    parser.add_argument("--config", type=Path, default=Path("configs/training/qwen3.yaml"))
    parser.add_argument("--suite", type=Path, default=Path("configs/evaluation/flink_holdout_v1.yaml"))
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--replay-ratio", type=float, default=0.25)
    parser.add_argument("--cpt", action="store_true")
    parser.add_argument("--dpo", action="store_true")
    parser.add_argument("--activate-on-pass", action="store_true")
    args = parser.parse_args(argv)
    if int(os.environ.get("WORLD_SIZE", 1)) > 1:
        parser.error("流水线仅支持单进程，请直接使用 python 运行")
    if args.max_new_tokens < 1 or not 0 <= args.replay_ratio < float("inf"):
        parser.error("生成长度须为正，回放比例须为非负有限数")
    try:
        return run(args)
    except (ValueError, OSError, KeyError, yaml.YAMLError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
