"""Replay evidence-backed answer pairs against the same judge used for draft review."""

import argparse
import json
from pathlib import Path

import yaml

from minillm.data.incremental import file_digest

if __package__:
    from .judge_flink_qa import CHECKS, evaluate_row, make_voter
else:
    from judge_flink_qa import CHECKS, evaluate_row, make_voter


def load_pairs(path):
    pairs = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("需要非空评审题组")
    root = Path("data/bigdata/raw").resolve()
    ids, prompts = set(), set()
    for pair in pairs:
        if not isinstance(pair, dict):
            raise ValueError("评审样本必须是映射")
        for field in ("id", "category", "source", "evidence", "prompt", "good", "bad"):
            if not isinstance(pair.get(field), str) or not pair[field].strip():
                raise ValueError(f"评审题缺少字段 {field}")
        if pair["id"] in ids or pair["prompt"] in prompts or pair["good"].strip() == pair["bad"].strip():
            raise ValueError(f"题号、问题或正反答案重复 {pair['id']}")
        ids.add(pair["id"])
        prompts.add(pair["prompt"])
        source = (root / pair["source"]).resolve()
        if not source.is_relative_to(root) or pair["evidence"] not in source.read_text(encoding="utf-8"):
            raise ValueError(f"无法核对引文 {pair['id']}")
    return pairs


def summarize(results):
    total = len(results)
    thresholds = []
    for cutoff in range(1, len(CHECKS) + 1):
        tp = sum(r["good"]["score"] >= cutoff for r in results)
        fp = sum(r["bad"]["score"] >= cutoff for r in results)
        thresholds.append(dict(cutoff=cutoff, tp=tp, fp=fp, tn=total-fp, fn=total-tp,
                               recall=tp/total, false_accept_rate=fp/total,
                               precision=tp/(tp+fp) if tp+fp else None,
                               accuracy=(tp+total-fp)/(2*total)))
    wins = sum(r["good"]["score"] > r["bad"]["score"] for r in results)
    ties = sum(r["good"]["score"] == r["bad"]["score"] for r in results)
    return dict(pairs=total, wins=wins, ties=ties, losses=total-wins-ties, thresholds=thresholds)


def calibrate(pairs, vote):
    results = []
    for pair in pairs:
        result = dict(id=pair["id"], category=pair["category"])
        for label in ("good", "bad"):
            row = dict(prompt=pair["prompt"], evidence=pair["evidence"], response=pair[label])
            votes = evaluate_row(row, vote)
            result[label] = dict(votes=votes, score=sum(v == "yes" for v in votes.values()))
        results.append(result)
        print(result["id"], result["good"]["score"], result["bad"]["score"], flush=True)
    categories = {name: summarize([r for r in results if r["category"] == name])
                  for name in sorted({r["category"] for r in results})}
    overall = summarize(results)
    cutoffs = [t["cutoff"] for t in overall["thresholds"] if t["fp"] == 0 and t["tp"] > 0]
    return dict(overall=overall, by_category=categories, results=results,
                zero_false_accept_cutoff=min(cutoffs, default=None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=Path("configs/evaluation/judge_flink_v1.yaml"))
    parser.add_argument("--judge", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--endpoint", help="显式发送评审样本至指定 HTTPS 对话接口")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("请使用新报告路径")
    pairs = load_pairs(args.suite)
    report = dict(judge=args.judge, backend="api" if args.endpoint else "local",
                  suite=str(args.suite), suite_sha256=file_digest(args.suite), checks=CHECKS)
    report.update(calibrate(pairs, make_voter(args)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(report["overall"])


if __name__ == "__main__":
    main()
