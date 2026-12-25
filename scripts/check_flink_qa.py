"""Audit a review table or evaluate rule coverage against paired controls."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from minillm.data.incremental import file_digest
from minillm.data.qa_rules import audit, findings
from minillm.data.review import FIELDS, evidence_index, read_table

if __package__:
    from .calibrate_flink_judge import load_pairs
else:
    from calibrate_flink_judge import load_pairs


def benchmark(suite):
    pairs = load_pairs(suite)
    results = []
    for pair in pairs:
        item = {label: findings(pair["prompt"], pair[label], pair["evidence"]) for label in ("good", "bad")}
        results.append(dict(id=pair["id"], category=pair["category"], **item))
    flagged_good = sum(bool(r["good"]) for r in results)
    flagged_bad = sum(bool(r["bad"]) for r in results)
    return dict(suite_sha256=file_digest(suite), pairs=len(results), flagged_good=flagged_good,
                flagged_bad=flagged_bad, false_accept_rate=1-flagged_bad/len(results),
                recall=1-flagged_good/len(results), results=results)


def check(corpus, review, existing, shared_evidence=False):
    index = evidence_index(corpus)
    rows = list(read_table(review, FIELDS))
    if not rows:
        raise ValueError("审核表为空")
    groups = defaultdict(list)
    for number, row in enumerate(rows, 1):
        groups[row["evidence"]].append(number)
        if (row["source"], row["sha256"]) not in index.get(row["evidence"], []):
            raise ValueError(f"第 {number} 条的原文或来源不符")
    results = audit(rows, existing)
    counts = Counter(flag.split(":")[0] for r in results for flag in r["flags"])
    report = dict(review_sha256=file_digest(review), corpus_sha256=file_digest(corpus / "manifest.json"),
                rows=len(rows), flagged=sum(bool(r["flags"]) for r in results),
                counts=dict(counts), results=results)
    shared = [numbers for numbers in groups.values() if len(numbers) > 1]
    if shared_evidence:
        report["shared_evidence"] = shared
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for func in (check, benchmark):
        cmd = commands.add_parser(func.__name__)
        cmd.set_defaults(func=func)
        cmd.add_argument("--output", type=Path, required=True)
        if func is check:
            cmd.add_argument("--shared-evidence", action="store_true", help="列出共用证据段落的题号，从 1 开始")
            cmd.add_argument("corpus", type=Path)
            cmd.add_argument("review", type=Path)
            cmd.add_argument("--existing", type=Path, default=Path("data/bigdata"))
        else:
            cmd.add_argument("--suite", type=Path, default=Path("configs/evaluation/judge_flink_v1.yaml"))
    args = vars(parser.parse_args())
    output = args.pop("output")
    report = args.pop("func")(**args)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print({k: v for k, v in report.items() if k != "results"})


if __name__ == "__main__":
    main()
