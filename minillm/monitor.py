"""Per-job metrics and bounded log queries for local training workers."""
import json
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape

from . import dispatch
from .data.incremental import file_digest


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def append(path, row):
    with path.open("ab") as stream:
        stream.write((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode())
        return stream.tell()


def event(folder, state):
    row = dict(time=timestamp(), status=state["status"], attempt=state.get("resume_count", 0) + 1)
    if "workflow" in state:
        row["workflow"] = state["workflow"]["status"]
    if "nodes" in state:
        row["nodes"] = {k: v["status"] for k, v in state["nodes"].items()}
    if "results" in state:
        row["completed"] = len(state["results"])
    for key in ("error", "pid", "loss", "priority", "current", "best", "stop_reason", "gpu_hours", "train_seconds"):
        if key in state:
            row[key] = state[key]
    if "elastic" in state:
        row["elastic"] = state["elastic"]
    if "checkpoint" in state:
        row["checkpoint_step"] = state["checkpoint"]["global_step"]
    try:
        append(folder / "events.jsonl", row)
    except OSError as exc:
        state["monitor_error"] = str(exc)


def rewind(folder, entry):
    # Uncommitted steps can have been recorded after the most recent checkpoint.
    path = folder / "metrics.jsonl"
    if path.exists():
        with path.open("r+b") as stream:
            stream.truncate(min(path.stat().st_size, entry.get("metrics_bytes", 0)))


class Recorder:
    def __init__(self, folder, state, total_steps):
        self.path = folder / "metrics.jsonl"
        self.state = state
        self.total = total_steps
        self.window = deque(maxlen=21)
        self.offset = state.get("checkpoint", {}).get("metrics_bytes", 0)

    def record(self, progress, stage, step, loss, lr, samples, **extra):
        now = time.monotonic()
        self.window.append((now, samples))
        intervals = len(self.window) - 1
        speed = throughput = eta = None
        if intervals:
            duration = max(now - self.window[0][0], 1e-9)
            speed = intervals / duration
            throughput = (sum(n for _, n in self.window) - self.window[0][1]) / duration
            eta = (self.total - step) / speed
        progress.update(stage=stage, global_step=step, total_steps=self.total, loss=loss, lr=lr,
                        time=timestamp(), steps_per_second=speed, samples_per_second=throughput,
                        eta_seconds=0 if step == self.total else eta, **extra)
        self.state["progress"] = progress
        try:
            self.offset = append(self.path, dict(progress, attempt=self.state.get("resume_count", 0) + 1))
        except OSError as exc:
            self.state["monitor_error"] = str(exc)


def tail(stream, limit, *, complete=True):
    """Seek backwards by blocks instead of scanning a whole training run."""
    end = stream.seek(0, 2)
    start = end
    remaining = limit + 1
    while start and remaining > 0 and end - start < 8 * 1024 * 1024:
        size = min(start, 65536)
        start -= size
        stream.seek(start)
        remaining -= stream.read(size).count(b"\n")
    stream.seek(start)
    if start:
        stream.readline(65536)
    rows = deque(maxlen=limit)
    while stream.tell() < end:
        offset = stream.tell()
        line = stream.readline(end - offset)
        if not line or (complete and not line.endswith(b"\n")):
            break
        rows.append((offset, line))
    return rows


def logs(args, folder, state):
    if args.limit > 1000 or (args.offset is not None and args.offset < 0):
        raise ValueError("limit 最大为 1000，offset 不能为负")
    path = folder / {"events": "events.jsonl", "worker": "worker.log", "metrics": "metrics.jsonl"}[args.source]
    rows = []
    offset = args.offset or 0
    if path.exists():
        with path.open("rb") as stream:
            size = stream.seek(0, 2)
            live = state["status"] in ("queued", "running")
            if args.offset is None:
                recent = tail(stream, args.limit, complete=live)
                offset = recent[0][0] if recent else 0
            if offset > size:
                raise ValueError("日志已回退，请从 offset 0 重新读取")
            stream.seek(offset)
            start = offset
            while len(rows) < args.limit and stream.tell() < size:
                line = stream.readline(min(size - stream.tell(), 65536))
                if not line or (live and not line.endswith(b"\n") and len(line) < 65536):
                    break
                rows.append(line.decode("utf-8", errors="replace").rstrip("\r\n"))
                offset = stream.tell()
                if offset - start >= 1048576:
                    break
    return dict(job_id=args.job_id, status=state["status"], source=args.source, lines=rows,
                attempt=state.get("resume_count", 0) + 1, next_offset=offset)


def metrics(args, folder, state):
    if args.limit > 10000:
        raise ValueError("limit 最大为 10000")
    path = folder / "metrics.jsonl"
    history = []
    if path.exists():
        with path.open("rb") as stream:
            history = [json.loads(line) for _, line in tail(stream, args.limit)]
    result = dict(job_id=args.job_id, status=state["status"], history=history,
                  latest=history[-1] if history else state.get("progress"))
    if args.output:
        target = Path(args.output)
        if target.suffix.lower() != ".svg" or not history:
            raise ValueError("导出曲线需要 .svg 新文件和至少一条指标记录")
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf-8") as stream:
            stream.write(chart(args.job_id, history))
        result["output"] = str(target.resolve())
    return result


def chart(name, history):
    first, last = history[0]["global_step"], history[-1]["global_step"]
    losses = [r["loss"] for r in history]
    low, high = min(losses), max(losses)
    pad = (high - low) * 0.1 or max(abs(low) * 0.05, 0.01)
    low, high = low - pad, high + pad
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="840" height="360" viewBox="0 0 840 360">',
             '<rect width="840" height="360" fill="#fafcff"/>',
             '<g font-family="sans-serif" fill="#233451" font-size="13">',
             f'<text x="28" y="32" font-size="18" font-weight="bold">{escape(name)} · Training loss</text>',
             f'<text x="806" y="32" text-anchor="end">Latest {losses[-1]:.5g}</text>']
    for i in range(5):
        y = 64 + i * 58
        value = high - i * (high - low) / 4
        parts.append(f'<path d="M90 {y}H806" stroke="#dce4ef"/>')
        parts.append(f'<text x="80" y="{y+4}" text-anchor="end">{value:.5g}</text>')
    ticks = min(5, last - first)
    for i in range(ticks + 1):
        step = first + round((last - first) * i / max(1, ticks))
        x = 90 + 716 * (step - first) / max(1, last - first)
        parts.append(f'<text x="{x}" y="318" text-anchor="middle">{step}</text>')
    points = []
    for row in history:
        x = 90 + 716 * (row["global_step"] - first) / max(1, last - first)
        y = 64 + 232 * (high - row["loss"]) / (high - low)
        points.append(f"{x:.2f},{y:.2f}")
    parts.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="#1267cb" stroke-width="2"/>')
    parts.append(f'<circle cx="{x}" cy="{y}" r="4" fill="#1267cb"/>')
    parts.append('<text x="448" y="346" text-anchor="middle">Global step</text></g></svg>')
    return "\n".join(parts)


def diagnose(args, folder, state):
    status = state["status"]
    result = dict(job_id=args.job_id, status=status, error=state.get("error"),
                  monitor_error=state.get("monitor_error"), progress=state.get("progress"))
    if status == "queued":
        queue = dispatch.show(args)
        result["queue"] = next((item for item in queue["queued"] if item["job_id"] == args.job_id), None)
    if status in ("failed", "interrupted", "paused"):
        from . import jobs, qwen_jobs

        entry = state.get("checkpoint")
        issues = []
        spec = state["plan"]
        if spec["directory"] != str(folder) or jobs.plan_digest(spec) != state["plan_hash"]:
            issues.append("任务目录或计划已变化")
        elif spec["architecture"] == "qwen3":
            try:
                qwen_jobs.verify(spec)
            except (ValueError, OSError) as exc:
                issues.append(str(exc))
        if not entry:
            issues.append("没有可恢复的检查点")
        else:
            result["checkpoint_step"] = entry["global_step"]
            path = folder / f"checkpoint-{entry['global_step']}.pt"
            if path.name != entry["file"] or not path.is_file() or file_digest(path) != entry["sha256"]:
                issues.append("检查点缺失或摘要不匹配")
        for name, expected in state["plan"]["hashes"].items():
            path = folder / "inputs" / name
            if not path.is_file() or file_digest(path) != expected:
                issues.append(f"输入副本缺失或已变化 {name}")
        if (folder / "cancel").exists() or (folder / "model").exists():
            issues.append("已请求取消或已有导出模型")
        result["issues"] = issues
        result["suggestion"] = "检查错误并修复输入，无法恢复时请换任务名重新提交" if issues else "可尝试 job resume"
        if not issues and "local_world_size" in spec:
            result["suggestion"] = "使用相同节点布局通过 torchrun 启动 minillm.torchrun resume"
        if status == "interrupted":
            result["error"] = "工作进程退出且未记录终态，请查看 worker 日志"
    return result


TASK_DIRS = {"job": "", "dag": ".dags", "experiment": ".experiments", "goal": ".goals"}


def tasks(args):
    from . import jobs

    rows = []
    for kind, directory in TASK_DIRS.items():
        if args.kind and kind != args.kind:
            continue
        root = Path(args.jobs_dir) / directory
        for path in sorted(root.glob("*/status.json")):
            state = jobs.read_status(path.parent)
            row = dict(kind=kind, task_id=path.parent.name, status=state["status"])
            if "workflow" in state:
                row["workflow"] = state["workflow"]["status"]
            for key in ("current", "best", "stop_reason", "gpu_hours", "train_seconds", "error"):
                if key in state:
                    row[key] = state[key]
            rows.append(row)
    return rows


def events(args):
    from . import jobs

    if not 0 <= args.timeout <= 30 or args.offset < 0:
        raise ValueError("timeout 须为 0 到 30 秒，offset 不能为负")
    root = Path(args.jobs_dir) / TASK_DIRS[args.kind]
    folder = jobs.job_dir(root, args.task_id)
    deadline = time.monotonic() + args.timeout
    path = folder / "events.jsonl"
    rows, offset = [], args.offset
    while True:
        state = jobs.read_status(folder)
        if path.exists():
            with path.open("rb") as stream:
                if offset > stream.seek(0, 2):
                    raise ValueError("事件游标超出文件长度")
                if offset:
                    stream.seek(offset - 1)
                    if stream.read(1) != b"\n":
                        raise ValueError("事件游标须位于行首")
                stream.seek(offset)
                for _ in range(100):
                    line = stream.readline()
                    if not line.endswith(b"\n"):
                        break
                    rows.append(json.loads(line))
                    offset = stream.tell()
        live = state["status"] in ("queued", "running") or state.get("workflow", {}).get("status") in (
            "registering", "evaluating", "activating")
        if rows or not live or time.monotonic() >= deadline:
            return dict(kind=args.kind, task_id=args.task_id, status=state["status"], events=rows,
                        next_offset=offset)
        time.sleep(0.2)
