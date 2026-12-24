"""按文件名顺序读取预训练文本或问答对。"""

import json
from pathlib import Path

from ..tokenizer.tokenizer import BOS, EOS, encode, prompt_ids


def records(path, sft):
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(root)
    files = sorted(root.rglob("*")) if root.is_dir() else [root]
    for file in files:
        if not file.is_file():
            continue
        if file.suffix == ".txt" and not sft:
            text = file.read_text(encoding="utf-8").strip()
            if text:
                yield (text,)
        elif file.suffix == ".jsonl":
            with file.open(encoding="utf-8") as stream:
                for number, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    yield parse_record(line, sft, file, number)


def parse_record(line, sft, file, number):
    keys = ("prompt", "response") if sft else ("text",)
    try:
        record = json.loads(line)
        values = tuple(record[key] for key in keys)
        if not all(isinstance(v, str) and v.strip() for v in values):
            raise ValueError
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{file}:{number} 需要非空字符串字段 {keys}") from error
    return values


def samples(path, limit, sft):
    for record in records(path, sft):
        if sft:
            prompt, response = record
            prefix = prompt_ids(prompt)
            ids = prefix + encode(response) + [EOS]
            if len(ids) - 1 > limit:
                raise ValueError("问答样本超出 max_length，请增大上下文长度")
            yield ids[:-1], [-100] * (len(prefix) - 1) + ids[len(prefix):]
        else:
            ids = [BOS, *encode(record[0]), EOS]
            for i in range(0, len(ids) - 1, limit):
                chunk = ids[i:i + limit + 1]
                yield chunk[:-1], chunk[1:]


def parse_pair(line):
    row = json.loads(line)
    prompt, chosen, rejected = (row[k].strip() for k in ("prompt", "chosen", "rejected"))
    if not all((prompt, chosen, rejected)) or chosen == rejected:
        raise ValueError("偏好对不能为空或完全相同")
    return (prompt, chosen), (prompt, rejected)
