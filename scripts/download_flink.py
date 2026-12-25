"""从固定版本仓库恢复原始语料，写入前核对已记录的文件摘要。"""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

import yaml

from minillm.data.builder import BASE


KAFKA_DOC = "https://raw.githubusercontent.com/apache/flink-connector-kafka/v3.3.0/docs/content.zh/docs/connectors/datastream/kafka.md"


def restore(config):
    raw = Path("data/bigdata/raw").resolve()
    docs = yaml.safe_load(config.read_text(encoding="utf-8"))["documents"]
    for doc in docs:
        url = doc["source"]
        path = (config.parent / doc["path"]).resolve()
        if not (url.startswith(BASE) or url == KAFKA_DOC) or not path.is_relative_to(raw) or path.suffix != ".md":
            raise ValueError(f"无效来源或路径 {url} {path}")
        if path.exists():
            data = path.read_bytes()
        else:
            with urlopen(url, timeout=30) as response:
                data = response.read()
        if hashlib.sha256(data).hexdigest() != doc["sha256"]:
            raise ValueError(f"源文件校验失败 {path}")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--connectors", action="store_true", help="校验和补齐连接器清单")
    group.add_argument("--expanded", action="store_true", help="校验和补齐扩展清单")
    args = parser.parse_args()
    name = "flink-connectors" if args.connectors else "flink-expanded" if args.expanded else "flink"
    restore(Path("configs/data") / f"{name}.yaml")
