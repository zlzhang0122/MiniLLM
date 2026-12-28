"""Version local training inputs without modifying the source dataset."""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .dataset import parse_pair, parse_record

INDEX = "dataset.json"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def inputs(root):
    for stage in ("cpt", "sft", "dpo"):
        folder = root / stage
        if not folder.exists():
            continue
        single = folder / "train.jsonl"
        shards = folder / "train"
        if single.exists() and shards.exists():
            raise ValueError(f"{stage} 同时存在 train.jsonl 和 train/")
        for path in sorted(folder.rglob("*.jsonl")):
            if (path.parent == folder and path.stem in {"train", "validation", "test"}) or shards in path.parents:
                yield path


def inspect_file(path, stage):
    sha = hashlib.sha256()
    sources = Counter()
    with path.open("rb") as stream:
        for n, line in enumerate(stream, 1):
            sha.update(line)
            if not line.strip():
                continue
            if path.suffix == ".txt":
                line.decode("utf-8")
                sources["(unknown)"] += 1
                continue
            try:
                row = json.loads(line)
                if row.get("status", "approved") != "approved":
                    raise ValueError("样本尚未批准")
                if stage == "dpo":
                    parse_pair(line)
                else:
                    parse_record(line, stage == "sft", path, n)
                source = row.get("source") or "(unknown)"
                if not isinstance(source, str):
                    raise ValueError("source 需要字符串")
                sources[source] += 1
            except (ValueError, AttributeError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}:{n} 无效的 {stage} 数据，{exc}") from exc
    if not sources:
        raise ValueError(f"空数据文件 {path}")
    return dict(sha256=sha.hexdigest(), rows=sum(sources.values()), sources=dict(sources))


def inventory(root, stage=None):
    if stage is not None:
        paths = [root] if root.is_file() else list(root.glob("train.*"))
        if (stage not in ("pretrain", "sft") or len(paths) != 1
                or paths[0].suffix not in ((".txt", ".jsonl") if stage == "pretrain" else (".jsonl",))):
            raise ValueError("预训练使用 TXT 或 JSONL，问答训练使用 JSONL")
        path = paths[0]
        return {"train" + path.suffix: inspect_file(path, stage)}
    files = {}
    for path in inputs(root):
        relative = path.relative_to(root)
        files[relative.as_posix()] = inspect_file(path, relative.parts[0])
    if not any(name.split("/")[1] in ("train", "train.jsonl") for name in files):
        raise ValueError("没有训练数据")
    manifest = root / "manifest.json"
    if manifest.exists():
        files["manifest.json"] = dict(sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
    return files


def verify(root):
    info = json.loads((root / INDEX).read_text(encoding="utf-8"))
    version = info.pop("version")
    if digest(info) != version or inventory(root, info.get("stage")) != info["files"]:
        raise ValueError(f"数据快照已变化 {root}")
    return dict(version=version, **info)


def reference(root):
    if not (root / INDEX).exists():
        return None
    info = verify(root)
    return dict(path=str(root.resolve()), version=info["version"], parent=info["parent"])


def create(source, output, parent=None, *, stage=None):
    if output.exists():
        raise FileExistsError(output)
    if output.resolve().is_relative_to(source.resolve()):
        raise ValueError("快照必须保存在源目录外")
    previous = reference(parent) if parent else None
    if parent and previous is None:
        raise ValueError("父版本缺少 dataset.json")
    if source.is_file():
        stage = stage or ("pretrain" if source.suffix == ".txt" else "sft")
    elif stage:
        raise ValueError("仅单文件注册需要指定 stage")
    if (source / INDEX).exists():
        original = verify(source)
        stage = original.get("stage")
        files = original["files"]
    else:
        files = inventory(source, stage)
    info = dict(origin=str(source.resolve()), parent=previous and previous["version"], files=files)
    if stage:
        info["stage"] = stage
    info["version"] = digest(info)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "snapshot"
        for name in files:
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source if source.is_file() else source / name, root / name)
        (root / INDEX).write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        verify(root)
        root.rename(output)
    return info


def diff(left, right):
    old, new = verify(left)["files"], verify(right)["files"]
    return changes(old, new)


def changes(old, new):
    return {name: dict(before=old.get(name), after=new.get(name))
            for name in sorted(old.keys() | new.keys()) if old.get(name) != new.get(name)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for action, fields in ((create, ["source", "output"]), (verify, ["root"]), (diff, ["left", "right"])):
        cmd = sub.add_parser(action.__name__)
        cmd.set_defaults(func=action)
        for field in fields:
            cmd.add_argument(field, type=Path)
        if action is create:
            cmd.add_argument("--parent", type=Path)
    args = vars(parser.parse_args())
    func = args.pop("func")
    print(json.dumps(func(**args), indent=2, ensure_ascii=False))
