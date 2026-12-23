"""按源文档隔离 Flink 1.20 训练、验证和测试主题。"""

import csv
import hashlib
import json
import re
import unicodedata
from pathlib import Path

BASE = "https://raw.githubusercontent.com/apache/flink/release-1.20.0/docs/content.zh/docs/"
GROUPS = {
    "dev/datastream/fault-tolerance/": ("checkpointing", "state"),
    "ops/state/": ("checkpoints", "savepoints", "state_backends"),
    "dev/datastream/operators/": ("windows", "process_function", "asyncio", "overview"),
    "dev/datastream/event-time/": ("generating_watermarks",),
    "dev/datastream/": ("execution_mode",),
}
SOURCES = {t: BASE + group + t + ".md" for group, names in GROUPS.items() for t in names}


def split(topic):
    if topic in {"asyncio", "generating_watermarks"}:
        return "test"
    if topic in {"execution_mode", "savepoints"}:
        return "validation"
    return "train"


def clean(markdown):
    text = re.sub(r"\A---.*?\n---|<!--.*?-->|\x60\x60\x60.*?\x60\x60\x60", "", markdown, flags=re.S)
    text = re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\{\{.*?\}\}|<[^>]+>|[\x60*]", "", text)
    for line in text.splitlines():
        line = " ".join(line.split())
        if 25 <= len(line) <= 400 and not line.startswith(("#", "|", "!")):
            if re.search("[一-鿿]{3}|[a-zA-Z]{3} [a-zA-Z]{3}", line):
                yield line


def key(text):
    return re.sub(r"\W+", "", unicodedata.normalize("NFKC", text).casefold())


def build(root):
    root = Path(root)
    files = {f"{kind}/{part}": [] for kind in ("sft", "cpt")
             for part in ("train", "validation", "test")}
    seen = set()
    hashes = {}
    for topic, source in SOURCES.items():
        raw = (root / "raw" / (topic + ".md")).read_bytes()
        hashes[source] = hashlib.sha256(raw).hexdigest()
        for text in clean(raw.decode()):
            norm = key(text)
            if norm and norm not in seen:
                files["cpt/" + split(topic)].append(dict(source=source, text=text))
                seen.add(norm)
    prompts = set()
    with (root / "questions.tsv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            topic = row.pop("topic")
            norm = key(row["prompt"])
            if not norm or not row["response"].strip() or norm in prompts:
                raise ValueError(f"重复或无效的问题 {row}")
            prompts.add(norm)
            files["sft/" + split(topic)].append(dict(source=SOURCES[topic], **row))
    for name, rows in files.items():
        if not rows:
            raise ValueError(f"空数据集 {name}")
        path = root / (name + ".jsonl")
        path.parent.mkdir(exist_ok=True)
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                        encoding="utf-8")
    report = {"counts": {k: len(v) for k, v in files.items()}, "sources": hashes}
    (root / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(build("data/bigdata")["counts"])
