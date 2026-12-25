"""Build source-attributed CPT shards from a YAML document inventory."""

import argparse
import hashlib
import json
import re
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from .builder import key

SPLITS = ("test", "validation", "train")


def paragraphs(text, markdown):
    if markdown:
        text = re.sub(r"<table\b[^>]*>.*?</table>", "\n\n", text, flags=re.I | re.S)
        text = re.sub(r"\{\{[<%].*?[>%]\}\}", "", text, flags=re.S)
        text = re.sub(r"\A---[ \t]*\n.*?\n---[ \t]*(?:\n|$)|<!--.*?-->", "", text, flags=re.S)
    block = []
    fence = None
    for line in text.splitlines() + [""]:
        line = line.strip()
        if markdown:
            if fence:
                if re.fullmatch(re.escape(fence[0]) + "{%d,}" % len(fence), line):
                    fence = None
                continue
            # A backtick fence cannot contain backticks in its info string.
            match = re.match(r"`{3,}(?=[^`]*$)|~{3,}", line)
            if match:
                fence = match.group()
                line = ""
            elif line.startswith(("#", "|", "!")):
                line = ""
            else:
                line = re.sub(r"\[([^]]+)\]\([^)]*\)", r"\1", line)
                line = re.sub(r"</?(?:br|div|span|a|p|sup|sub|strong|em|code)\b[^>]*>", "", line)
                line = re.sub(r"`([^`]+)`|[`*]", r"\1", line).strip()
        if not line or re.match(r"^(?:[-+] |\d+\. )", line):
            if block:
                yield " ".join(block)
                block.clear()
        if line:
            block.append(" ".join(line.split()))


def chunks(paragraph, limit=400):
    while len(paragraph) > limit:
        end = max(paragraph.rfind(c, 0, limit) for c in "。！？；.!?; ") + 1
        if end < limit // 2:
            end = limit
        yield paragraph[:end].strip()
        paragraph = paragraph[end:].strip()
    yield paragraph


def records(base, docs, split, seen, documents):
    for doc in docs:
        if doc["split"] != split:
            continue
        path = base / doc["path"]
        suffix = path.suffix.lower()
        if suffix not in (".md", ".txt"):
            raise ValueError(f"不支持的格式 {path}")
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != doc.get("sha256", digest):
            raise ValueError(f"源文件校验失败 {path}")
        source = doc.get("source", doc["path"])
        stats = dict(source=source, split=split, sha256=digest,
                     accepted=0, filtered=0, duplicates=0)
        documents.append(stats)
        text = raw.decode("utf-8-sig").replace("\r\n", "\n")
        for paragraph in paragraphs(text, suffix == ".md"):
            for part in chunks(paragraph):
                if len(part) < 25 or not re.search("[一-鿿]{3}|[a-zA-Z]{3} [a-zA-Z]{3}", part):
                    stats["filtered"] += 1
                    continue
                fingerprint = hashlib.sha256(key(part).encode()).digest()
                if fingerprint in seen:
                    stats["duplicates"] += 1
                    continue
                seen.add(fingerprint)
                stats["accepted"] += 1
                yield dict(source=source, text=part)


def build_corpus(config, output):
    config, output = Path(config), Path(output)
    if output.exists():
        raise FileExistsError(output)
    raw_config = config.read_bytes()
    settings = yaml.safe_load(raw_config)
    size = settings.get("shard_size", 10000)
    if type(size) is not int or size < 1:
        raise ValueError("shard_size 必须为正整数")
    docs = settings["documents"]
    sources = set()
    for doc in docs:
        source = doc.get("source", doc["path"])
        if not isinstance(source, str) or not source.strip() or source in sources:
            raise ValueError(f"来源为空或重复 {source}")
        sources.add(source)
        if doc["split"] not in SPLITS:
            raise ValueError(f"未知分组 {doc['split']}")
    counts = dict.fromkeys(SPLITS, 0)
    report = dict(config_sha256=hashlib.sha256(raw_config).hexdigest(), counts=counts, documents=[])
    seen = set()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "dataset"
        (root / "cpt/train").mkdir(parents=True)
        for split in SPLITS:
            with ExitStack() as files:
                stream = None
                for row in records(config.parent, docs, split, seen, report["documents"]):
                    n = counts[split]
                    if stream is None or (split == "train" and n % size == 0):
                        files.close()
                        name = f"train/part-{n // size:06d}.jsonl" if split == "train" else split + ".jsonl"
                        stream = files.enter_context((root / "cpt" / name).open("x", encoding="utf-8"))
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    counts[split] += 1
            if not counts[split] and (split == "train" or any(d["split"] == split for d in docs)):
                raise ValueError(f"清洗去重后分组为空 {split}")
        (root / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
        root.rename(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(build_corpus(args.config, args.output)["counts"])
