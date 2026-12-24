"""Version local Qwen training inputs without modifying the source dataset."""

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


def inventory(root):
    files = {}
    for path in inputs(root):
        stage = path.relative_to(root).parts[0]
        sha = hashlib.sha256()
        sources = Counter()
        with path.open("rb") as stream:
            for n, line in enumerate(stream, 1):
                sha.update(line)
                if not line.strip():
                    continue
                if stage == "dpo":
                    parse_pair(line)
                else:
                    parse_record(line, stage == "sft", path, n)
                sources[json.loads(line).get("source") or "(unknown)"] += 1
        if not sources:
            raise ValueError(f"空数据文件 {path}")
        files[path.relative_to(root).as_posix()] = dict(sha256=sha.hexdigest(), rows=sum(sources.values()),
                                                       sources=dict(sources))
    if not any(name.split("/")[1] in ("train", "train.jsonl") for name in files):
        raise ValueError("没有训练数据")
    manifest = root / "manifest.json"
    if manifest.exists():
        files["manifest.json"] = dict(sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
    return files


def verify(root):
    info = json.loads((root / INDEX).read_text(encoding="utf-8"))
    version = info.pop("version")
    if digest(info) != version or inventory(root) != info["files"]:
        raise ValueError(f"数据快照已变化 {root}")
    return dict(version=version, **info)


def reference(root):
    if not (root / INDEX).exists():
        return None
    info = verify(root)
    return dict(path=str(root.resolve()), version=info["version"], parent=info["parent"])


def create(source, output, parent=None):
    if output.exists():
        raise FileExistsError(output)
    if output.resolve().is_relative_to(source.resolve()):
        raise ValueError("快照必须保存在源目录外")
    previous = reference(parent) if parent else None
    if parent and previous is None:
        raise ValueError("父版本缺少 dataset.json")
    files = verify(source)["files"] if (source / INDEX).exists() else inventory(source)
    info = dict(origin=str(source.resolve()), parent=previous and previous["version"], files=files)
    info["version"] = digest(info)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "snapshot"
        for name in files:
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, root / name)
        (root / INDEX).write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        verify(root)
        root.rename(output)
    return info


def diff(left, right):
    old, new = verify(left)["files"], verify(right)["files"]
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
