"""Rebuild Flink review tables with evidence and pending AI revisions."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from minillm.data.builder import key
from minillm.data.corpus import build_corpus
from minillm.data.review import FIELDS, draft, read_table
from scripts.check_flink_qa import check
from scripts.flink_overlap import BASE, numbered, overlaps, references

BATCHES = ("expanded", "connectors", "lakehouse", "diagnosis", "deployment")
EXTRA_BATCHES = ("practice", "reliability")


def prepare(output, *, practice=False, all_batches=False):
    edits = {}
    for version in ("v1", "v2"):
        path = Path(f"reports/flink-revisions-{version}.json")
        batch = json.loads(path.read_text(encoding="utf-8"))
        if edits.keys() & batch.keys():
            raise ValueError(f"{path} 与此前修订题号重复")
        edits.update(batch)
    output.mkdir(parents=True, exist_ok=False)
    revised = []
    with TemporaryDirectory() as tmp:
        for name in BATCHES:
            corpus = output / name
            build_corpus(f"configs/data/flink-{name}.yaml", corpus)
            raw = Path(tmp) / f"{name}.tsv"
            if name == "expanded":
                rows = list(read_table(Path("reports/flink-semantic-v1.tsv"), FIELDS))
                extra = [BASE / f"{part}.tsv" for part in ("operations", "lifecycle", "architecture")]
                draft(corpus, BASE / "streaming.tsv", raw, also=extra)
            else:
                rows = []
                draft(corpus, BASE / raw.name, raw)
            rows.extend(read_table(raw, FIELDS))
            for number, row in enumerate(rows, 1):
                ident = f"{name}:{number}"
                if row["status"] != "pending" or row["reviewer"]:
                    raise ValueError(f"{ident} 已有审核记录")
                if ident in edits:
                    edit = edits.pop(ident)
                    if row["prompt"] != edit["prompt"] or row["response"] != edit["before"]:
                        raise ValueError(f"{ident} 原稿已变化")
                    row["response"] = edit["after"]
            revised.extend(numbered(name, rows))
            table = output / raw.name
            with table.open("x", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS, delimiter="\t", lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            result = check(corpus, table, BASE)
            if result["flagged"]:
                raise ValueError(f"{name} 存在待核对项 {result['counts']}")
    if edits:
        raise ValueError(f"未匹配的修订 {list(edits)}")
    extras = EXTRA_BATCHES if all_batches else ("practice",) if practice else ()
    refs = list(references(all_suites=bool(extras)))
    seen = {key(prompt) for _, prompt, _ in revised + refs}
    for name in extras:
        table = output / f"{name}.tsv"
        corpus = output / "expanded"
        draft(corpus, BASE / table.name, table)
        result = check(corpus, table, BASE, shared_evidence=True)
        if result["flagged"] or result["shared_evidence"]:
            raise ValueError(f"{name} 存在规则警告或共用证据")
        for row in numbered(name, read_table(table, FIELDS)):
            norm = key(row[1])
            if norm in seen:
                raise ValueError(f"{row[0]} 与已有问题重复 {row[1]}")
            seen.add(norm)
            revised.append(row)
        table.with_suffix(".json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = dict(candidates=len(revised), references=len(refs), matches=overlaps(revised, refs))
    (output / "overlap.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--practice", action="store_true", help="另生成工程实践题审核表")
    parser.add_argument("--all-batches", action="store_true", help="生成全部审核表，包含工程实践和故障调优题")
    args = parser.parse_args()
    prepare(args.output, practice=args.practice, all_batches=args.all_batches)
