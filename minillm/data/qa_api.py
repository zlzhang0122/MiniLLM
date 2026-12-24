"""Optional HTTPS chat transport for explicitly configured QA jobs."""

import json
import os
from http.client import HTTPSConnection
from urllib.parse import urlsplit


def chat(endpoint, model, prompt, limit):
    url = urlsplit(endpoint)
    if url.scheme != "https" or not url.hostname or url.username is not None or url.fragment:
        raise ValueError("请提供不含登录信息的 HTTPS 对话接口地址")
    headers = {"Content-Type": "application/json"}
    token = os.environ.get("MINILLM_QA_API_KEY")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    body = json.dumps(dict(model=model, messages=[dict(role="user", content=prompt)],
                           temperature=0, max_tokens=limit))
    conn = HTTPSConnection(url.hostname, url.port, timeout=60)
    try:
        target = (url.path or "/") + ("?" + url.query if url.query else "")
        conn.request("POST", target, body, headers)
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"对话接口请求失败 HTTP {response.status}")
        value = json.loads(response.read())["choices"][0]["message"]["content"]
        if not isinstance(value, str) or not value.strip():
            raise ValueError("对话接口返回空内容")
        return value.strip()
    finally:
        conn.close()
