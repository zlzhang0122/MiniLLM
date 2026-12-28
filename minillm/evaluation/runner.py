"""Evaluate local models through the same inference engine as the Agent CLI."""
import hashlib
import json
from pathlib import Path

from .. import registry
from ..inference import LLM
from .suite import api_review, compare, parse_suite, score_answers


def assess_local(reference, path, cases, limit):
    model = LLM(path)
    outputs = model.generate([case["prompt"] for case in cases], max_tokens=limit)
    result = score_answers(cases, (row.text for row in outputs))
    return dict(model=reference, path=path, api_review=api_review(result["examples"]), **result)


def evaluate(args, *, source=None):
    if args.promote and (not args.model.startswith("@") or args.model in ("@", "@active")):
        raise ValueError("达标激活需要 @候选版本或 @别名")
    output = Path(args.output) if args.output is not None else None
    if output and output.exists():
        raise ValueError("评测报告已存在，请使用新文件名")
    if source is None:
        source = Path(args.suite).read_bytes()
    suite = parse_suite(source)
    report = dict(suite=str(Path(args.suite).resolve()), suite_sha256=hashlib.sha256(source).hexdigest(),
                  max_new_tokens=args.max_tokens, thresholds=suite["thresholds"])
    references = {"candidate": args.model}
    if args.baseline is not None:
        references["baseline"] = args.baseline
    paths = {}
    for role, reference in references.items():
        path = Path(registry.resolve(reference, args.registry)).resolve()
        if not reference.strip() or not path.is_dir():
            raise ValueError(f"请指定本地模型目录或注册版本：{reference}")
        paths[role] = str(path)
    if args.promote and paths["candidate"] == paths["baseline"]:
        raise ValueError("候选版本已经激活")

    for role, path in paths.items():
        report[role] = assess_local(references[role], path, suite["cases"], args.max_tokens)
    if args.baseline is not None:
        report["gate"] = compare(report["candidate"], report["baseline"], suite["thresholds"])

    # Persist evidence before changing deployment. A failed write must prevent promotion.
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
        report["output"] = str(output.resolve())
    if args.promote:
        report["activated"] = None
        if report["gate"]["passed"]:
            report["activated"] = registry.switch(
                args.model[1:], args.registry, expected_active_path=paths["baseline"],
                expected_candidate_path=paths["candidate"])
    return report
