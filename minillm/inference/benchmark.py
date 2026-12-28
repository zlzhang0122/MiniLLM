"""Closed-loop load tests for a resident MiniLLM completion service."""
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection, HTTPException
from math import ceil
from pathlib import Path
from threading import Barrier, Lock
from time import perf_counter
from urllib.parse import urlsplit

from .. import monitor, services


def distribution(values):
    ordered = sorted(values)
    n = len(ordered)
    result = dict(samples=n, mean=sum(ordered) / n if n else None)
    for p in (50, 95, 99):
        result[f"p{p}"] = ordered[ceil(n * p / 100) - 1] if n else None
    return result


def measure(port, payload, timeout):
    conn = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        start = perf_counter()
        conn.request("POST", "/v1/completions", payload, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            return dict(error=f"http_{response.status}")
        first = usage = version = None
        finished = False
        for line in response:
            if not line.startswith(b"data: "):
                continue
            received = perf_counter()
            if line.strip() == b"data: [DONE]":
                if not finished or not usage:
                    break
                count = usage["completion_tokens"]
                if type(count) is not int or count < 0 or (count and first is None):
                    break
                return dict(latency_ms=(received - start) * 1000, completion_tokens=count, version=version,
                            ttft_ms=(first - start) * 1000 if count else None)
            chunk = json.loads(line[6:])
            if not isinstance(chunk, dict):
                return dict(error="invalid_stream")
            version = chunk.get("system_fingerprint")
            if version is not None and not isinstance(version, str):
                return dict(error="invalid_stream")
            if chunk["choices"]:
                if first is None:
                    first = received
                finished = chunk["choices"][0]["finish_reason"] is not None
            else:
                usage = chunk["usage"]
        return dict(error="incomplete_stream")
    except TimeoutError:
        return dict(error="timeout")
    except (HTTPException, OSError):
        return dict(error="connection")
    except (ValueError, KeyError, IndexError, TypeError):
        return dict(error="invalid_stream")
    finally:
        conn.close()


def batch(port, payloads, timeout, concurrency, count):
    # All clients start together. Each issues its next request on completion.
    workers = min(concurrency, count)
    barrier = Barrier(workers + 1, timeout=30)
    indices = iter(range(workers, count))
    lock = Lock()

    def client(index):
        barrier.wait()
        results = []
        while index is not None:
            results.append(measure(port, payloads[index % len(payloads)], timeout))
            with lock:
                index = next(indices, None)
        return results

    with ThreadPoolExecutor(max_workers=workers) as pool:
        clients = [pool.submit(client, index) for index in range(workers)]
        start = perf_counter()
        barrier.wait()
        rows = [row for future in clients for row in future.result()]
        elapsed = perf_counter() - start
    return rows, elapsed


def summarize(rows, elapsed):
    ok = [row for row in rows if "error" not in row]
    tokens = sum(row["completion_tokens"] for row in ok)
    return dict(requests=len(rows), succeeded=len(ok), failed=len(rows)-len(ok),
                errors=dict(Counter(r["error"] for r in rows if "error" in r)),
                versions=dict(Counter(r["version"] for r in ok if r.get("version"))),
                elapsed_seconds=elapsed, requests_per_second=len(ok)/elapsed,
                completion_tokens=tokens, tokens_per_second=tokens/elapsed,
                latency_ms=distribution(r["latency_ms"] for r in ok),
                ttft_ms=distribution(r["ttft_ms"] for r in ok if r["ttft_ms"] is not None))


def run(args):
    levels = args.concurrency or [1]
    if len(set(levels)) != len(levels) or max(levels) > min(args.requests, 128):
        raise ValueError("各档并发数不可重复，且不能超过请求数或 128")
    if args.warmup < 0 or any(not p.strip() for p in args.prompt):
        raise ValueError("预热次数不能为负，提示词不能为空")
    output = Path(args.output) if args.output else None
    if output and output.exists():
        raise ValueError("报告已存在，请使用新文件名")
    state = services.status(args)
    if state["status"] != "running":
        raise ValueError("请先启动常驻推理服务")
    port = urlsplit(state["base_url"]).port
    payloads = [json.dumps(dict(model=args.name, prompt=p, max_tokens=args.max_tokens, stream=True,
                                stream_options=dict(include_usage=True)), ensure_ascii=False).encode()
                for p in args.prompt]
    config = state["config"]
    capacity = {k: config[k] for k in ("max_num_seqs", "max_num_batched_tokens", "max_requests")}
    report = dict(capacity=capacity, service=args.name, started=monitor.timestamp(), device=state["allocation"]["device"],
                  model=state.get("deployment", {}).get("version", state["config"]["model"]),
                  prompt_count=len(payloads), max_tokens=args.max_tokens, warmup=args.warmup,
                  timeout=args.timeout, results=[])
    for concurrency in levels:
        warmup_errors = {}
        if args.warmup:
            warm, _ = batch(port, payloads, args.timeout, concurrency, args.warmup)
            warmup_errors = dict(Counter(r["error"] for r in warm if "error" in r))
        rows, elapsed = batch(port, payloads, args.timeout, concurrency, args.requests)
        report["results"].append(dict(concurrency=concurrency, warmup_errors=warmup_errors,
                                      **summarize(rows, elapsed)))
    report["finished"] = monitor.timestamp()
    final = services.status(args)
    report["same_target_at_end"] = (final["status"] == "running" and final.get("pid") == state["pid"]
                                    and final.get("deployment", {}).get("version")
                                    == state.get("deployment", {}).get("version"))
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
    return report
