"""Loopback-only HTTP worker for a single resident MiniLLM engine."""
import json
import os
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

from .. import resources, services
from .deployment import Deployment
from .sampling_params import SamplingParams


def prompt_for(body, chat, qwen):
    if not chat:
        prompt = body.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt 需要非空字符串")
        return prompt
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages 需要非空数组")
    for msg in messages:
        if (not isinstance(msg, dict) or set(msg) != {"role", "content"}
                or msg["role"] not in ("user", "assistant", "system")
                or not isinstance(msg["content"], str) or not msg["content"].strip()):
            raise ValueError("仅支持 system、user、assistant 文本消息")
    if messages[-1]["role"] != "user":
        raise ValueError("最后一条消息须来自 user")
    if qwen:
        return messages
    if len(messages) == 1:
        return messages[0]["content"]
    return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"


def sampling(body, chat):
    options = {"max_tokens", "temperature", "top_p", "seed", "frequency_penalty", "presence_penalty"}
    allowed = options | {"model", "stream", "stream_options", "messages" if chat else "prompt"}
    if body.keys() - allowed:
        raise ValueError("不支持的字段 " + ", ".join(sorted(body.keys() - allowed)))
    if type(body.get("stream", False)) is not bool:
        raise ValueError("stream 需要布尔值")
    if "stream_options" in body:
        opts = body["stream_options"]
        if (not body.get("stream") or not isinstance(opts, dict) or set(opts) != {"include_usage"}
                or type(opts["include_usage"]) is not bool):
            raise ValueError("stream_options 需要开启 stream 并指定布尔值 include_usage")
    params = {k: body[k] for k in options if k in body}
    for key, value in params.items():
        if type(value) not in (int, float) or abs(value) > 2**63 - 1:
            raise ValueError(f"{key} 需要有效数字")
    if "seed" in params and type(params["seed"]) is not int:
        raise ValueError("seed 需要整数")
    if params.get("max_tokens", 128) < 1:
        raise ValueError("max_tokens 必须为正整数")
    return SamplingParams(**params)


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(15)
        self.streaming = False

    def reply(self, status, body):
        data = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def error(self, status, message, kind="invalid_request_error"):
        self.reply(status, {"error": dict(message=message, type=kind, param=None, code=None)})

    def do_GET(self):
        if self.path == "/health":
            self.reply(200, dict(status="ok", model=self.server.name, **self.server.deployment.health()))
        elif self.path == "/v1/models":
            model = dict(id=self.server.name, object="model", created=self.server.created, owned_by="minillm")
            self.reply(200, dict(object="list", data=[model]))
        else:
            self.error(404, "未知路径")

    def do_POST(self):
        if self.path not in ("/v1/chat/completions", "/v1/completions"):
            return self.error(404, "未知路径")
        if self.headers.get_content_type() != "application/json":
            return self.error(415, "需要 application/json")
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 1048576:
                return self.error(413, "请求体需要 1 到 1048576 字节")
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError("请求体须为 JSON 对象")
            if body.get("model") != self.server.name:
                return self.error(404, "未知模型，请查询 /v1/models")
            chat = self.path == "/v1/chat/completions"
            params = sampling(body, chat)
            self.generate(body, params, chat, body.get("stream", False))
        except (ConnectionError, TimeoutError):
            return
        except (ValueError, RecursionError) as exc:
            if not self.streaming:
                self.error(400, str(exc))
        except Exception:
            import traceback
            traceback.print_exc()
            if not self.streaming:
                self.error(500, "推理失败，请查看服务日志", "server_error")

    def event(self, chunk):
        data = json.dumps(chunk, ensure_ascii=False) if chunk else "[DONE]"
        self.wfile.write(f"data: {data}\n\n".encode())

    def generate(self, body, params, chat, stream):
        rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex
        kind = "chat.completion" if chat else "text_completion"
        if stream and chat:
            kind += ".chunk"
        meta = dict(id=rid, model=self.server.name, created=int(time.time()), object=kind)
        request = self.server.deployment.submit(rid, params, lambda qwen: prompt_for(body, chat, qwen))
        if request is None:
            return self.error(503, "推理队列已满，请稍后重试", "server_busy")
        if request.version:
            meta["system_fingerprint"] = request.version
        try:
            result = request.receive()
            prompt_tokens = request.prompt_tokens
            if stream:
                self.streaming = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                if chat:
                    self.event(dict(meta, choices=[dict(index=0, delta={"role": "assistant"}, finish_reason=None)]))
            include_usage = body.get("stream_options", {}).get("include_usage", False)
            first = True
            sent = 0
            while True:
                if stream or result.finished:
                    choice = dict(index=0, finish_reason=result.finish_reason)
                    # A partial UTF-8 character can decode to a temporary replacement character.
                    text = result.text if result.finished else result.text.rstrip("�")
                    delta = text[sent:]
                    sent = len(text)
                    if chat and stream:
                        choice["delta"] = dict(content=delta)
                    elif chat:
                        choice["message"] = dict(role="assistant", content=text)
                    else:
                        choice["text"] = delta
                    response = dict(meta, choices=[choice])
                    if stream and (delta or result.finished or (first and include_usage)):
                        # Signal the first generated token even if its UTF-8 sequence is incomplete.
                        self.event(response)
                        first = False
                    if result.finished and (not stream or include_usage):
                        count = len(result.token_ids)
                        usage = dict(prompt_tokens=prompt_tokens, completion_tokens=count,
                                     total_tokens=prompt_tokens + count)
                        if stream:
                            self.event(dict(meta, choices=[], usage=usage))
                        else:
                            self.reply(200, dict(response, usage=usage))
                if result.finished:
                    break
                result = request.receive()
            if stream:
                self.event(None)
        finally:
            request.cancelled.set()


class Server(ThreadingHTTPServer):
    # Finish active requests before releasing the GPU reservation.
    daemon_threads = False
    request_queue_size = 128

    def server_close(self):
        super().server_close()
        if hasattr(self, "deployment"):
            self.deployment.close()


class Stopped(Exception):
    pass


def serve(folder):
    state = json.loads((folder / "status.json").read_text())
    spec = state["config"]

    def check_stop():
        if (folder / "stop").exists():
            raise Stopped

    try:
        torch.set_num_threads(1)
        check_stop()
        with resources.reserve(Path(spec["jobs_dir"]), spec["device"], check_stop) as allocation:
            with Server(("127.0.0.1", spec["port"]), Handler) as server:
                server.name = spec["name"]
                server.deployment = Deployment(folder, state, allocation["device"])
                server.created = int(time.time())
                server.timeout = 0.2
                check_stop()
                url = f"http://127.0.0.1:{server.server_port}"
                state.update(status="running", pid=os.getpid(), base_url=url + "/v1",
                             health_url=url + "/health", allocation=allocation)
                services.publish(folder, state)
                server.deployment.start()
                while not (folder / "stop").exists():
                    server.handle_request()
    except Stopped:
        pass
    except Exception as exc:
        services.publish(folder, dict(state, status="failed", error=str(exc)))
        raise
    state.pop("pid", None)
    services.publish(folder, dict(state, status="stopped"))


if __name__ == "__main__":
    serve(Path(sys.argv[1]))
