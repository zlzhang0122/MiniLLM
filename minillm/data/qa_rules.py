"""Deterministic evidence checks. Findings are review hints, never approvals."""

import re
import unicodedata
from collections import defaultdict
from decimal import Decimal

from .builder import key
from .incremental import training_rows

UNITS = {"毫秒": 1, "ms": 1, "秒": 1000, "s": 1000, "分钟": 60000, "min": 60000,
         "小时": 3600000, "h": 3600000}
NUMBER = r"[+-]?\d+(?:\.\d+)?"
DURATION = re.compile(rf"(?<![\w.])(?:({NUMBER})\s*或(?:者)?\s*)?({NUMBER})\s*(毫秒|秒|分钟|小时|ms|min|s|h)(?![A-Za-z])", re.ASCII)
IDENT = r"[A-Za-z][A-Za-z0-9_]*"
QUANTITY = re.compile(r"(?<![\w.])([+-]?\d+(?:\.\d+)?)\s*(%|KiB|MiB|GiB|KB|MB|GB|字节|条|次|个)", re.ASCII)
COUNT = re.compile(r"(一个或(?:者)?多个|多个|一个|\d+个)\s*_?(" + IDENT + r")")
TOPICS = (
    ("接口", "REST", "RPC"),
    ("单位", "毫秒", "秒", "分钟", "小时", "字节", "ms"),
    ("类型", "类型", "类型信息", "type"),
    ("哪些任务", "任务", "Task"),
    ("间隔", "间隔", "周期", "毫秒", "秒", "分钟"),
    ("返回值", "返回", "结果", "输出"),
)


def normalize(value):
    return unicodedata.normalize("NFKC", value).strip()


def durations(text):
    values = {Decimal(number) * UNITS[unit] for first, last, unit in DURATION.findall(text)
              for number in (first, last) if number}
    if "每秒一次" in text:
        values.add(Decimal(1000))
    return values


def findings(prompt, response, evidence):
    question, answer, source = map(normalize, (prompt, response, evidence))
    flags = []
    if not key(question) or not key(answer):
        return ["empty"]
    if "____" in question:
        stem = question.split(":", 1)[-1].split("。", 1)[0]
        if key(stem.replace("____", answer)).replace("_", "") not in key(source).replace("_", ""):
            flags.append("cloze_mismatch")
        return flags

    # Match method names, not receiver variables or argument names.
    identifiers = set(re.findall(IDENT, source.replace("`", "")))
    calls = set(re.findall(r"(" + IDENT + r")\s*\(", answer))
    for name in sorted(calls - identifiers):
        flags.append("unsupported_call:" + name)

    expected = durations(source) | durations(question)
    for value in sorted(durations(answer) - expected):
        flags.append(f"unsupported_duration_ms:{value}")
    quantities = {(Decimal(n), unit) for n, unit in QUANTITY.findall(source + " " + question)}
    for number, unit in QUANTITY.findall(answer):
        if quantities and (Decimal(number), unit) not in quantities:
            flags.append(f"unsupported_quantity:{number}{unit}")
    if expected and "毫秒" in source:
        for name, number in re.findall(r"(" + IDENT + r")\(\s*(\d+)\s*\)", answer):
            if name in identifiers and Decimal(number) not in expected:
                flags.append("interval_mismatch:" + number)

    def component_counts(value):
        for count, name in COUNT.findall(value.replace("_", "")):
            yield name, count.replace("或者", "或").replace("一个", "1个")

    counts = set(component_counts(source))
    components = {name for name, _ in counts}
    for name, count in component_counts(answer):
        if name in components and (name, count) not in counts:
            flags.append("count_mismatch:" + name)

    for topic, *terms in TOPICS:
        if topic == "间隔" and "单位" in question:
            continue
        if topic in question and any(t in source for t in terms) and not any(t in answer for t in terms):
            flags.append("missing_topic:" + topic)
    if ("missing_topic:单位" not in flags and "单位" in question and "毫秒" in source
            and not re.search(r"毫秒|\bms\b", answer, re.ASCII)):
        flags.append("missing_unit:毫秒")
    if re.search(r"如何(?:设置|配置|安装|部署)|具体步骤", question) and not re.search(
            r"调用|通过|首先|命令|参数|步骤|配置项|[a-zA-Z]+\(", source):
        flags.append("procedure_not_shown")
    return flags


def audit(rows, existing=None):
    history = defaultdict(set)
    if existing:
        for fields, _ in training_rows(existing, "sft"):
            history[key(fields["prompt"])].add(normalize(fields["response"]))
    groups = defaultdict(list)
    for number, row in enumerate(rows, 1):
        groups[key(row["prompt"])].append((number, normalize(row["response"])))
    results = []
    for number, row in enumerate(rows, 1):
        norm = key(row["prompt"])
        answer = normalize(row["response"])
        flags = findings(row["prompt"], answer, row["evidence"])
        related = [i for i, _ in groups[norm] if i != number]
        other = {value for i, value in groups[norm] if i != number} | history[norm]
        if answer in other:
            flags.append("duplicate")
        if other - {answer}:
            flags.append("possible_conflict")
        results.append(dict(number=number, prompt=row["prompt"], flags=flags, related=related,
                            in_history=bool(history[norm])))
    return results
