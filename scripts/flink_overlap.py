"""Rank Flink question and answer overlaps for review without changing approvals."""

import argparse
import json
from pathlib import Path

from minillm.data.builder import key
from minillm.data.review import FIELDS, read_table
from minillm.evaluation.suite import load_suite

BASE = Path("data/bigdata")
PREFIXES = ("Flink 1.20 中，", "Flink CDC 3.3.0 MySQL Source 中，", "Flink CDC 3.3 Paimon Pipeline 中，",
            "Iceberg 1.7.1 Flink 写入中，", "Flink Kafka 连接器 3.3.0 中，")


def candidates():
    rows = list(read_table(Path("reports/flink-semantic-v1.tsv"), FIELDS))
    for name in ("streaming", "operations", "lifecycle", "architecture"):
        rows.extend(read_table(BASE / f"{name}.tsv", ("quote", "prompt", "response")))
    yield from numbered("expanded", rows)
    for name in ("connectors", "lakehouse", "diagnosis", "deployment"):
        yield from numbered(name, read_table(BASE / f"{name}.tsv", ("quote", "prompt", "response")))


def numbered(name, rows):
    for number, row in enumerate(rows, 1):
        yield f"{name}:{number}", row["prompt"], row["response"]


def references(*, all_suites=False):
    for split in ("train", "validation", "test"):
        lines = (BASE / "sft" / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
        for number, line in enumerate(lines, 1):
            row = json.loads(line)
            yield f"sft/{split}:{number}", row["prompt"], row["response"]
    names = ("flink", "flink_holdout_v1", "flink_extra_v1")
    if all_suites:
        names = sorted(path.stem for path in Path("configs/evaluation").glob("flink*.yaml"))
    for name in names:
        for case in load_suite(Path("configs/evaluation") / f"{name}.yaml")["cases"]:
            yield f"{name}:{case['id']}", case["prompt"], case["expected"]


def bigrams(text):
    normalized = key(text)
    if len(normalized) == 1:
        return {normalized}
    return set(zip(normalized, normalized[1:]))


def features(row):
    _, prompt, answer = row
    for prefix in PREFIXES:
        prompt = prompt.removeprefix(prefix)
    return bigrams(prompt), bigrams(answer)


def dice(left, right):
    return 2 * len(left & right) / (len(left) + len(right)) if left and right else 0.0


def overlaps(rows, refs):
    prior = [(row, features(row)) for row in refs]
    matches = []
    for row in rows:
        question, answer = features(row)
        for other, (q, a) in prior:
            qs, ans = dice(question, q), dice(answer, a)
            if qs >= 0.5 or ans >= 0.55 or qs + ans >= 0.75:
                matches.append(dict(candidate=row[0], other=other[0], question=round(qs, 3),
                                    answer=round(ans, 3), prompts=[row[1], other[1]]))
        prior.append((row, (question, answer)))
    return sorted(matches, key=lambda m: m["question"] + m["answer"], reverse=True)


def report():
    rows, refs = list(candidates()), list(references())
    return dict(candidates=len(rows), references=len(refs), matches=overlaps(rows, refs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(len(result["matches"]), "pairs")
