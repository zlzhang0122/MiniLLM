"""Call a MiniLLM API node or preview placement across SSH-forwarded nodes."""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

from .api import TRAINING, READ


def request(client, port, call=None):
    url = f"http://127.0.0.1:{port}/v1/"
    response = client.get(url + "tools") if call is None else client.post(url + "call", json=call)
    result = response.json()
    if response.status_code != 200 or not result["success"]:
        raise ValueError(result["error"]["message"])
    return result["data"]


def choose(client, ports, call):
    if (not isinstance(call, dict) or not isinstance(call.get("name"), str)
            or call["name"] not in TRAINING | {"workflow_submit"} or not isinstance(call.get("arguments"), dict)
            or call["arguments"].get("dry_run") is not True):
        raise ValueError("自动选址仅允许 dry_run=true 的训练预览")

    def probe(port):
        try:
            preview = request(client, port, call)
            plan = preview["plan"]
            queue = request(client, port, dict(name="queue_list", arguments={}))
            inventory = request(client, port, dict(name="resource_list", arguments={}))
            device = plan["device"]
            gpus = [gpu for gpu in inventory["gpus"] if device in ("cuda", "auto", gpu["device"])]
            free = sum(not gpu["reserved"] for gpu in gpus)
            full = 0 < queue["max_running"] <= len(queue["running"])
            busy = bool(gpus) and free < plan["world_size"]
            score = (full or busy, device == "auto" and not gpus,
                     len(queue["queued"]), len(queue["running"]), -free, port)
            return score, preview
        except (ValueError, KeyError, OSError, httpx.HTTPError) as exc:
            return None, str(exc)

    import httpx
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = dict(zip(ports, pool.map(probe, ports)))
    scores = [score for score, _ in results.values() if score is not None]
    errors = {port: result for port, (score, result) in results.items() if score is None}
    if not scores:
        raise ValueError(f"无可用节点 {errors}")
    port = min(scores)[-1]
    return dict(port=port, preview=results[port][1], errors=errors)


def query_nodes(client, ports, call):
    import httpx

    if not isinstance(call.get("name"), str) or call["name"] not in READ:
        raise ValueError("跨节点查询仅支持只读工具")

    def query(port):
        try:
            return dict(port=port, data=request(client, port, call))
        except (ValueError, OSError, httpx.HTTPError) as exc:
            return dict(port=port, error=str(exc))

    with ThreadPoolExecutor(max_workers=8) as pool:
        return list(pool.map(query, ports))


def main():
    import httpx
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["tools", "call", "place", "query"])
    parser.add_argument("--port", type=int, action="append")
    args = parser.parse_args()
    ports = list(dict.fromkeys(args.port or [8090]))
    try:
        if any(not 1 <= p <= 65535 for p in ports) or (args.operation not in ("place", "query") and len(ports) != 1):
            raise ValueError("请指定有效端口，仅 place 和 query 可指定多个端口")
        token = os.environ.get("MINILLM_TOKEN")
        if not token:
            raise ValueError("请设置 MINILLM_TOKEN")
        call = None if args.operation == "tools" else json.load(sys.stdin)
        if args.operation != "tools" and not isinstance(call, dict):
            raise ValueError("请传入工具调用对象")
        with httpx.Client(headers={"Authorization": f"Bearer {token}"}, trust_env=False, timeout=120) as client:
            if args.operation == "query":
                data = query_nodes(client, ports, call)
            elif args.operation == "place":
                data = choose(client, ports, call)
            else:
                data = request(client, ports[0], call)
        print(json.dumps(dict(success=True, data=data), ensure_ascii=False))
    except (ValueError, OSError, httpx.HTTPError) as exc:
        print(json.dumps(dict(success=False, error=dict(type=type(exc).__name__, message=str(exc))), ensure_ascii=False))
        return 1


if __name__ == "__main__":
    sys.exit(main())
