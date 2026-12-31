"""Local registry for MiniLLM checkpoints and Qwen LoRA runs. Artifacts stay in place."""

import hashlib
import json
import math
import pickle
import re
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

import yaml

from .data.incremental import file_digest

DEFAULT_REGISTRY = "outputs/registry.sqlite"


def artifacts(folder):
    if (folder / ".exporting").exists():
        raise ValueError("模型还在导出")
    if (folder / "config.yaml").exists():
        if (folder / "adapter_config.json").exists():
            raise ValueError("模型目录同时包含 MiniLLM 和 Qwen3 配置")
        return {name: file_digest(folder / name) for name in ("config.yaml", "model.pt")}
    names = {"adapter_config.json", "adapter_model.safetensors", "metrics.json",
             "tokenizer.json", "tokenizer_config.json"}
    names.update(p.name for p in folder.glob("*.json"))
    names.update(p.name for p in folder.glob("*.jinja"))
    if (folder / "merges.txt").exists():
        names.add("merges.txt")
    return {name: file_digest(folder / name) for name in sorted(names)}


def summarize(folder):
    hashes = artifacts(folder)
    if "model.pt" in hashes:
        from .inference import LLM

        # Verify the checkpoint can actually be loaded before accepting a version.
        try:
            model = LLM(folder)
        except (RuntimeError, KeyError, TypeError, EOFError, pickle.UnpicklingError, yaml.YAMLError) as exc:
            raise ValueError("无效的 MiniLLM 模型配置或权重") from exc
        return dict(kind="minillm", architecture=model.model.config.architecture,
                    is_chat=model.is_chat, hashes=hashes)
    report = json.loads((folder / "metrics.json").read_text())
    adapter = json.loads((folder / "adapter_config.json").read_text())
    scores = {}
    protocol = [report["config"]["max_new_tokens"]]
    for split in (("validation",) if report.get("validation_only") else ("validation", "test")):
        values = report["after_" + split]
        examples = [(x["question"], x["expected"]) for x in values["examples"]]
        if not examples:
            raise ValueError("缺少评测样本")
        protocol.append(examples)
        for key in ("answer_loss", "exact_match"):
            value = values[key]
            if not math.isfinite(value):
                raise ValueError("评测指标必须是有限数值")
            scores[f"{split}_{key}"] = value
    parent = report.get("incremental", {}).get("parent", report.get("base"))
    if parent and not (Path(parent) / "adapter_config.json").exists():
        parent = None
    return dict(base=adapter["base_model_name_or_path"],
                parent_path=str(Path(parent).resolve()) if parent else None,
                dataset_version=report.get("dataset", {}).get("version"),
                snapshot=report.get("snapshot") or report.get("incremental", {}).get("incoming_snapshot"),
                parent_dataset=report.get("incremental", {}).get("parent_dataset"),
                scores=scores, regression=report.get("retention", {}).get("regression"),
                protocol=hashlib.sha256(json.dumps(protocol).encode()).hexdigest(), hashes=hashes)


@contextmanager
def database(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS versions (name TEXT PRIMARY KEY, path TEXT UNIQUE, "
                   "metadata TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP)")
        db.execute("CREATE TABLE IF NOT EXISTS deployments (id INTEGER PRIMARY KEY, name TEXT)")
        db.execute("CREATE TABLE IF NOT EXISTS aliases (alias TEXT PRIMARY KEY, name TEXT NOT NULL)")
        db.execute("BEGIN IMMEDIATE")
        yield db


def validate_name(name):
    if not re.fullmatch(r"[\w][\w.-]*", name) or name == "active":
        raise ValueError("版本名或别名应以字母、数字或下划线开头，不能使用 active")


def check_available(db, name, folder):
    validate_name(name)
    if (db.execute("SELECT 1 FROM versions WHERE name=? OR path=?", (name, str(folder))).fetchone()
            or db.execute("SELECT 1 FROM aliases WHERE alias=?", (name,)).fetchone()):
        raise ValueError("版本名、别名或模型目录已经注册")


def check_registration(name, folder, registry=DEFAULT_REGISTRY):
    with database(registry) as db:
        check_available(db, name, Path(folder).resolve())


def register(name, folder, registry=DEFAULT_REGISTRY, *, job=None):
    folder = Path(folder).resolve()
    check_registration(name, folder, registry)
    metadata = summarize(folder)
    if job is not None:
        metadata["job"] = job
    with database(registry) as db:
        check_available(db, name, folder)
        db.execute("INSERT INTO versions(name,path,metadata) VALUES(?,?,?)",
                   (name, str(folder), json.dumps(metadata)))


def set_alias(alias, name, registry=DEFAULT_REGISTRY):
    validate_name(alias)
    with database(registry) as db:
        if db.execute("SELECT 1 FROM versions WHERE name=?", (alias,)).fetchone():
            raise ValueError("别名不能覆盖版本名")
        checked_path(db, name)
        db.execute("INSERT INTO aliases(alias,name) VALUES(?,?) "
                   "ON CONFLICT(alias) DO UPDATE SET name=excluded.name", (alias, name))
    return dict(alias=alias, name=name)


def canonical(db, name):
    row = db.execute("SELECT name FROM aliases WHERE alias=?", (name,)).fetchone()
    return row[0] if row else name


def active(db):
    row = db.execute("SELECT name FROM deployments ORDER BY id DESC LIMIT 1").fetchone()
    return row[0] if row else None


def checked_path(db, name):
    row = db.execute("SELECT path,metadata FROM versions WHERE name=?", (name,)).fetchone()
    if not row:
        raise ValueError(f"未注册版本或尚未激活版本：{name}")
    path, metadata = row
    if artifacts(Path(path)) != json.loads(metadata)["hashes"]:
        raise ValueError(f"版本 {name} 文件已变化，拒绝加载")
    return path


def resolve(model, registry=DEFAULT_REGISTRY):
    if not str(model).startswith("@"):
        return model
    if not Path(registry).is_file():
        raise ValueError("模型注册表不存在")
    with database(registry) as db:
        name = str(model)[1:]
        return checked_path(db, active(db) if name == "active" else canonical(db, name))


def switch(name=None, registry=DEFAULT_REGISTRY, *, expected_active_path=None, expected_candidate_path=None):
    """Push a deployment or pop back to the preceding verified version."""
    with database(registry) as db:
        if expected_active_path is not None:
            if checked_path(db, active(db)) != expected_active_path:
                raise ValueError("当前版本与评测基线不同，拒绝切换")
        if name is None:
            row = db.execute("SELECT name FROM deployments ORDER BY id DESC LIMIT 1 OFFSET 1").fetchone()
            if not row:
                raise ValueError("没有可回滚的版本")
            name = row[0]
            checked_path(db, name)
            db.execute("DELETE FROM deployments WHERE id=(SELECT MAX(id) FROM deployments)")
        else:
            name = canonical(db, name)
            path = checked_path(db, name)
            if expected_candidate_path is not None and path != expected_candidate_path:
                raise ValueError("候选版本已变化，拒绝切换")
            if active(db) != name:
                db.execute("INSERT INTO deployments(name) VALUES(?)", (name,))
        return name


def versions(registry=DEFAULT_REGISTRY):
    with database(registry) as db:
        current = active(db)
        aliases = {}
        for alias, name in db.execute("SELECT alias,name FROM aliases ORDER BY alias"):
            aliases.setdefault(name, []).append(alias)
        rows = db.execute("SELECT name,path,metadata,created FROM versions ORDER BY rowid").fetchall()
    names = {path: name for name, path, _, _ in rows}
    result = {}
    for name, path, payload, created in rows:
        info = json.loads(payload)
        info.pop("hashes")
        parent = info.pop("parent_path", None)
        info.setdefault("kind", "qwen3")
        result[name] = dict(name=name, path=path, active=name == current, created=created,
                            parent=names.get(parent, parent), aliases=aliases.get(name, []), **info)
    return result


def select(names, registry=DEFAULT_REGISTRY):
    entries = versions(registry)
    candidates = [entries[name] for name in names] if names else [
        item for item in entries.values() if item["kind"] == "qwen3"]
    if any(item["kind"] != "qwen3" for item in candidates):
        raise ValueError("只支持比较有评测报告的 Qwen3 版本")
    if not candidates:
        raise ValueError("没有注册的 Qwen3 版本")
    if len({(item["protocol"], item["base"]) for item in candidates}) != 1:
        raise ValueError("基座、评测样本或生成长度不同，请指定可比较的版本")
    return sorted(candidates, key=lambda item: item["scores"]["validation_answer_loss"])
