"""Named, immutable local datasets. Publish the registration and snapshot together."""
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from . import snapshots

DEFAULT_DIR = "outputs/datasets"


def directory(root, name):
    if not re.fullmatch(r"[\w][\w.-]{0,95}", name):
        raise ValueError("数据版本名须以字母、数字或下划线开头，限 96 位，不含 @")
    return Path(root).resolve() / name


def entry(folder):
    path = folder / "registration.json"
    if not path.is_file():
        raise ValueError(f"未注册数据版本 {folder.name}")
    row = json.loads(path.read_text(encoding="utf-8"))
    return dict(row, name=folder.name, path=str(folder / "snapshot"))


def versions(root):
    return [entry(p.parent) for p in sorted(Path(root).resolve().glob("*/registration.json"))
            if not p.parent.name.startswith(".")]


def registration(info, parent):
    return dict(version=info["version"], origin=info["origin"], parent=parent,
                parent_version=info["parent"], stage=info.get("stage"),
                rows=sum(f.get("rows", 0) for f in info["files"].values()))


def verify(root, name):
    row = entry(directory(root, name))
    info = snapshots.verify(Path(row["path"]))
    expected = registration(info, row["parent"])
    if any(row.get(k) != v for k, v in expected.items()):
        raise ValueError(f"数据版本 {name} 与注册记录不一致")
    return dict(row, files=info["files"])


def register(args):
    source = Path(args.dataset).resolve()
    folder = directory(args.datasets_dir, args.name)
    if not source.exists():
        raise FileNotFoundError(source)
    if folder.is_relative_to(source):
        raise ValueError("注册目录必须在源数据目录之外")
    if folder.exists():
        raise ValueError("数据版本名或目录已存在")
    parent = verify(args.datasets_dir, args.parent) if args.parent else None
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent, prefix=".register-") as tmp:
        # Rename a non-empty directory so concurrent writers cannot replace a published version.
        pending = Path(tmp) / "pending"
        info = snapshots.create(source, pending / "snapshot",
                                Path(parent["path"]) if parent else None, stage=args.stage)
        if parent and info["parent"] != parent["version"]:
            raise ValueError("父快照在注册期间发生变化")
        row = registration(info, args.parent)
        (pending / "registration.json").write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
        pending.rename(folder)
    return entry(folder)


def diff(args):
    left = verify(args.datasets_dir, args.left)
    right = verify(args.datasets_dir, args.right)
    return snapshots.changes(left["files"], right["files"])


def resolve(value, root, stage=None):
    """Resolve a byte-model file or a Qwen directory, retaining the verified manifest."""
    if not str(value).startswith("@"):
        return Path(value).resolve(), None
    info = verify(root, str(value)[1:])
    path = Path(info["path"])
    if stage is None:
        if info["stage"]:
            raise ValueError("Qwen3 需要目录数据集")
    else:
        expected = "pretrain" if stage == "pretrain" else "sft"
        if info["stage"]:
            if info["stage"] != expected:
                raise ValueError("数据版本与训练阶段不匹配")
            path /= next(iter(info["files"]))
        else:
            key = "cpt/train.jsonl" if expected == "pretrain" else "sft/train.jsonl"
            if key not in info["files"]:
                raise ValueError(f"字节模型需要单个 {key} 文件")
            path /= key
    return path, info


def pin(spec, info, files):
    if info is None:
        return
    root = Path(info["path"])
    for name, path in files.items():
        key = path.relative_to(root).as_posix()
        if info["files"].get(key, {}).get("sha256") != spec["hashes"][name]:
            raise ValueError("数据文件与注册版本不一致")
    spec["snapshot"] = dict(name=info["name"], path=info["path"],
                            version=info["version"], parent=info["parent_version"])
