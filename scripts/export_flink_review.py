"""Collect approved Flink drafts into a single SFT update."""

import argparse
from pathlib import Path

from minillm.data.review import export_tables
from minillm.evaluation.suite import load_suite
from scripts.flink_overlap import BASE
from scripts.prepare_flink_review import BATCHES


def export_review(folder, output, existing=BASE):
    tables = [(folder / name, folder / f"{name}.tsv") for name in BATCHES]
    reserved = (case["prompt"] for path in Path("configs/evaluation").glob("flink*.yaml")
                for case in load_suite(path)["cases"])
    return export_tables(tables, existing, output, reserved=reserved)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--existing", type=Path, default=BASE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(export_review(args.folder, args.output, args.existing))
