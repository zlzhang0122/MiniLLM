"""Collect approved Flink drafts into a single SFT update."""

import argparse
import json
from pathlib import Path

from minillm.data.review import export_tables, plan_export
from minillm.evaluation.suite import load_suite
from scripts.flink_overlap import BASE
from scripts.prepare_flink_review import BATCHES, EXTRA_BATCHES


def export_review(folder, output, existing=BASE, *, skip_trained=False):
    tables = [(folder / name, folder / f"{name}.tsv") for name in BATCHES]
    for name in EXTRA_BATCHES:
        table = folder / f"{name}.tsv"
        if table.exists():
            tables.append((folder / "expanded", table))
    reserved = (case["prompt"] for path in Path("configs/evaluation").glob("flink*.yaml")
                for case in load_suite(path)["cases"])
    if output is None:
        _, summary = plan_export(tables, existing, reserved=reserved, skip_trained=skip_trained)
        return summary
    return export_tables(tables, existing, output, reserved=reserved, skip_trained=skip_trained)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--existing", type=Path, default=BASE)
    parser.add_argument("--skip-trained", action="store_true", help="跳过历史中完全相同的已批准问答")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--dry-run", action="store_true", help="只校验并统计各表进度")
    args = parser.parse_args()
    result = export_review(args.folder, args.output, args.existing, skip_trained=args.skip_trained)
    print(json.dumps(result, ensure_ascii=False, indent=2))
