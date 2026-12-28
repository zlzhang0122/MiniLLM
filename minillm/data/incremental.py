"""Prepare a reproducible update from a completed Qwen LoRA run."""

import hashlib
import json
import math
import random
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from .snapshots import inventory, reference
from .dataset import parse_pair, parse_record, records


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def training_rows(root, stage, expected=None):
    folder = root / stage
    single, parts = folder / "train.jsonl", folder / "train"
    if single.exists() and parts.exists():
        raise ValueError(f"{folder} 同时存在 train.jsonl 和 train/")
    paths = sorted(parts.rglob("*.jsonl")) if parts.is_dir() else [single]
    if not paths:
        raise ValueError(f"{folder} 没有训练分片")
    signatures = []
    for path in paths:
        digest = hashlib.sha256()
        count = 0
        with path.open("rb") as stream:
            for number, line in enumerate(stream, 1):
                if expected is not None:
                    digest.update(line)
                if not line.strip():
                    continue
                count += 1
                line = line.decode("utf-8")
                if stage == "dpo":
                    (prompt, chosen), (_, rejected) = parse_pair(line)
                    fields = dict(prompt=prompt, chosen=chosen, rejected=rejected)
                else:
                    values = parse_record(line, stage == "sft", path, number)
                    keys = ("prompt", "response") if stage == "sft" else ("text",)
                    fields = dict(zip(keys, values))
                yield fields, line.strip()
        signatures.append((path.relative_to(folder).as_posix(), count, digest.hexdigest()))
    actual = signatures if parts.is_dir() else signatures[0][2]
    if expected is not None and expected != actual:
        raise ValueError(f"上一轮 {stage} 训练数据已变化，请恢复原数据")


def ingest(db, root, stage, new, held_out, expected=None):
    added = duplicates = 0
    for fields, line in training_rows(root, stage, expected):
        if fields.get("prompt", "").strip() in held_out:
            raise ValueError(f"{stage} 训练问题与保留集重合，请移除后重试")
        canonical = json.dumps([v.strip() for v in fields.values()], ensure_ascii=False)
        key = hashlib.sha256(canonical.encode()).digest()
        result = db.execute("INSERT OR IGNORE INTO samples VALUES (?, ?, ?, ?)",
                            (stage, key, line, new))
        added += result.rowcount
        duplicates += 1 - result.rowcount
    return added, duplicates


def write_mix(db, folder, stage, count, ratio, seed):
    # SQLite sorts on disk for large updates. Stable row IDs break random ties.
    rng = random.Random(f"{seed}:{stage}")
    db.create_function("draw", 0, lambda: rng.getrandbits(62))
    limit = math.ceil(count * ratio)
    query = """
        WITH replay AS (
            SELECT rowid, line FROM samples WHERE stage=? AND fresh=0
            ORDER BY draw(), rowid LIMIT ?
        ), mix AS (
            SELECT rowid, line FROM samples WHERE stage=? AND fresh=1
            UNION ALL SELECT rowid, line FROM replay
        )
        SELECT line FROM mix ORDER BY draw(), rowid
    """
    (folder / stage).mkdir(exist_ok=True)
    with (folder / stage / "train.jsonl").open("w", encoding="utf-8") as stream:
        written = 0
        for line, in db.execute(query, (stage, limit, stage)):
            stream.write(line + "\n")
            written += 1
    return written - count


def prepare(parent, incoming, out, stages, ratio, seed):
    parent, incoming = Path(parent), Path(incoming)
    if not (parent / "adapter_config.json").is_file() or (parent / ".exporting").exists():
        raise ValueError("需要已完成导出的 LoRA 训练目录")
    incoming_snapshot = reference(incoming)
    previous = json.loads((parent / "metrics.json").read_text())
    if "after_test" not in previous:
        raise ValueError("上一轮尚未完成评测")
    root = Path(previous["config"]["dataset"])
    if "name" in previous.get("snapshot", {}):
        # Agent jobs copy only the selected stages, not the whole registered snapshot.
        actual = {key: item["sha256"] for key, item in inventory(root).items()}
        expected_files = {key: item["sha256"] for key, item in previous["dataset"]["files"].items()}
        if actual != expected_files:
            raise ValueError("上一轮任务输入已变化")
    elif "snapshot" in previous and reference(root) != previous["snapshot"]:
        raise ValueError("上一轮数据快照已变化")
    expected = {}
    if (parent / "latest.pt").exists():
        import torch

        signature = torch.load(parent / "latest.pt", weights_only=True, mmap=True,
                               map_location="cpu")["signature"]
        expected = dict(zip([*signature["stages"], "validation.jsonl", "test.jsonl"],
                            signature["hashes"], strict=True))
    target = out / "update"
    if target.exists():
        raise ValueError("增量快照已存在，请换新输出目录或使用 --resume")
    with TemporaryDirectory(dir=out) as tmp:
        folder = Path(tmp)
        (folder / "sft").mkdir()
        held_out = set()
        for split in ("validation.jsonl", "test.jsonl"):
            path = folder / "sft" / split
            shutil.copyfile(root / "sft" / split, path)
            if split in expected and file_digest(path) != expected[split]:
                raise ValueError(f"上一轮 {split} 已变化")
            held_out.update(prompt.strip() for prompt, _ in records(path, True))
        ledger = folder / "history.sqlite"
        if "incremental" in previous:
            shutil.copyfile(root / "history.sqlite", ledger)
            if file_digest(ledger) != previous["incremental"]["history_sha256"]:
                raise ValueError("上一轮增量历史已变化")
        stats = {}
        with closing(sqlite3.connect(ledger)) as db, db:
            db.execute("PRAGMA temp_store=FILE")
            if "incremental" in previous:
                db.execute("UPDATE samples SET fresh=0 WHERE fresh=1")
            else:
                db.execute("""CREATE TABLE samples (
                    stage TEXT, digest BLOB, line TEXT, fresh INTEGER, UNIQUE(stage, digest))""")
                for stage in ("cpt", "sft", "dpo"):
                    if (stage == "sft" and not previous.get("cpt_only")) or previous.get(stage):
                        ingest(db, root, stage, False, held_out, expected.get(stage))
            for stage in stages:
                if stage == "sft" and len(stages) > 1 and not (incoming / stage).exists():
                    stats[stage] = dict(added=0, duplicates=0, replay=0)
                    continue
                added, duplicate = ingest(db, incoming, stage, True, held_out)
                replay = write_mix(db, folder, stage, added, ratio, seed) if added else 0
                stats[stage] = dict(added=added, duplicates=duplicate, replay=replay)
        active = [stage for stage in stages if stats[stage]["added"]]
        if not active:
            raise ValueError("没有新增训练样本，已跳过增量训练")
        info = dict(parent=str(parent), incoming=str(incoming), replay_ratio=ratio,
                    requested=stages, stages=active, counts=stats, history_sha256=file_digest(ledger))
        if incoming_snapshot:
            info["incoming_snapshot"] = incoming_snapshot
        if "dataset" in previous:
            info["parent_dataset"] = previous["dataset"]["version"]
        (folder / "manifest.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
        folder.rename(target)
    return info


def retention(report):
    before, after = report["before_test"], report["after_test"]
    loss = after["answer_loss"] - before["answer_loss"]
    exact = after["exact_match"] - before["exact_match"]
    return dict(answer_loss_delta=loss, exact_match_delta=exact,
                regression=loss > 0 or exact < 0)
