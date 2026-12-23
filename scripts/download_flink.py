"""从固定版本仓库恢复原始语料，写入前核对已记录的文件摘要。"""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from minillm.data.builder import SOURCES


def main():
    root = Path("data/bigdata")
    hashes = json.loads((root / "manifest.json").read_text())["sources"]
    (root / "raw").mkdir(exist_ok=True)
    for name, url in SOURCES.items():
        path = root / "raw" / (name + ".md")
        if path.exists():
            data = path.read_bytes()
        else:
            with urlopen(url, timeout=30) as response:
                data = response.read()
        if hashlib.sha256(data).hexdigest() != hashes[url]:
            raise ValueError(f"源文件校验失败 {path}")
        if not path.exists():
            path.write_bytes(data)


if __name__ == "__main__":
    main()
