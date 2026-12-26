"""Attach training evidence to SFT drafts and export reviewed additions."""

import argparse
import csv
import json
import sqlite3
from contextlib import closing
from itertools import chain
from pathlib import Path

from .builder import key
from .dataset import parse_record
from .incremental import file_digest, training_rows

FIELDS = ("status", "reviewer", "prompt", "response", "source", "sha256", "evidence")


def evidence_index(corpus):
    manifest = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    hashes = {d["source"]: d["sha256"] for d in manifest["documents"] if d["split"] == "train"}
    index = {}
    for fields, line in training_rows(corpus, "cpt"):
        source = json.loads(line)["source"]
        if source not in hashes:
            raise ValueError(f"来源不属于训练集 {source}")
        index.setdefault(fields["text"], []).append((source, hashes[source]))
    return index


def read_table(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != list(columns):
            raise ValueError(f"{path} 表头应为 {columns}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path}:{reader.line_num} 列数错误")
            yield row


def draft(corpus, candidates, output, also=()):
    index = evidence_index(corpus)
    rows = []
    seen = set()
    tables = (read_table(path, ("quote", "prompt", "response")) for path in (candidates, *also))
    for row in chain.from_iterable(tables):
        norm = key(row["prompt"])
        if not norm or norm in seen or not row["response"].strip():
            raise ValueError(f"无效或重复的候选问答 {row['prompt']}")
        seen.add(norm)
        quote = row.pop("quote").strip()
        matches = [(text, src, digest) for text, refs in index.items() if quote in text
                   for src, digest in refs]
        if not quote or len(matches) != 1:
            raise ValueError(f"引文须唯一匹配一个训练段落：{quote}")
        text, source, digest = matches[0]
        rows.append(dict(status="pending", reviewer="", source=source, sha256=digest,
                         evidence=text, **row))
    if not rows:
        raise ValueError("候选表为空")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def historical_pairs(existing):
    # An incremental train file contains only new samples and a replay subset.
    ledger = existing / "history.sqlite"
    manifest = existing / "manifest.json"
    info = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    if "history_sha256" in info or ledger.exists():
        if not ledger.is_file() or info.get("history_sha256") != file_digest(ledger):
            raise ValueError("增量训练历史缺失或摘要不符")
        with closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            for ident, line in db.execute("SELECT rowid, line FROM samples WHERE stage='sft'"):
                yield parse_record(line, True, ledger, ident)
    else:
        for fields, _ in training_rows(existing, "sft"):
            yield fields["prompt"], fields["response"]


def held_out_prompts(existing):
    seen = set()
    for split in ("validation", "test"):
        with (existing / "sft" / f"{split}.jsonl").open(encoding="utf-8") as stream:
            seen.update(key(json.loads(line)["prompt"]) for line in stream if line.strip())
    return seen


def known_prompts(existing):
    return held_out_prompts(existing) | {key(prompt) for prompt, _ in historical_pairs(existing)}


def approved_rows(corpus, review, seen, counts):
    index = evidence_index(corpus)
    for row in read_table(review, FIELDS):
        if row["status"] in {"pending", "rejected"}:
            counts[row["status"]] += 1
            continue
        if row["status"] != "approved":
            raise ValueError(f"未知审核状态 {row['status']}")
        if (row["source"], row["sha256"]) not in index.get(row["evidence"], []):
            raise ValueError("证据或来源与训练语料不符")
        for field in ("reviewer", "prompt", "response"):
            row[field] = row[field].strip()
            if not row[field]:
                raise ValueError(f"{field} 不能为空")
        norm = key(row["prompt"])
        if not norm or norm in seen:
            raise ValueError(f"无效、重复或与保留集重合的问题 {row['prompt']}")
        seen.add(norm)
        yield row


def plan_export(tables, existing, *, reserved=(), skip_trained=False):
    seen = held_out_prompts(existing)
    seen.update(key(prompt) for prompt in reserved)
    candidates, summary = {}, {}
    for corpus, review in tables:
        counts = dict(pending=0, rejected=0, trained=0, new=0)
        summary[review.name] = counts
        for row in approved_rows(corpus, review, seen, counts):
            candidates[key(row["prompt"])] = (review, row)

    # Keep only this batch in memory and check every historical answer for conflicts.
    trained = set()
    for prompt, response in historical_pairs(existing):
        norm = key(prompt)
        if norm in candidates:
            review, row = candidates[norm]
            if not skip_trained or (prompt.strip(), response.strip()) != (row["prompt"], row["response"]):
                raise ValueError(f"{review} 与历史训练问题重复或答案冲突 {row['prompt']}")
            trained.add(norm)

    approved = []
    for norm, (review, row) in candidates.items():
        if norm in trained:
            summary[review.name]["trained"] += 1
        else:
            approved.append(json.dumps(row, ensure_ascii=False) + "\n")
            summary[review.name]["new"] += 1
    return approved, summary


def export_tables(tables, existing, output, *, reserved=(), skip_trained=False):
    approved, _ = plan_export(tables, existing, reserved=reserved, skip_trained=skip_trained)
    if not approved:
        raise ValueError("没有已批准的新增问答")
    output.mkdir(parents=True, exist_ok=False)
    (output / "sft").mkdir()
    (output / "sft/train.jsonl").write_text("".join(approved), encoding="utf-8")
    return len(approved)


def export(corpus, review, existing, output):
    return export_tables([(corpus, review)], existing, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for func in (draft, export):
        cmd = sub.add_parser(func.__name__)
        cmd.set_defaults(func=func)
        cmd.add_argument("corpus", type=Path)
        cmd.add_argument("candidates" if func is draft else "review", type=Path)
        if func is export:
            cmd.add_argument("--existing", type=Path, required=True)
        else:
            cmd.add_argument("--also", type=Path, action="append", default=[], help="合并其他候选表，可重复")
        cmd.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop("func")
    print(action.__name__, action(**args))
