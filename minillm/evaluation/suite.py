"""Rule-based domain checks and paired general-skill regression tests."""

import re
import unicodedata

import torch
import yaml
from torch.nn.utils.rnn import pad_sequence


def load_suite(path):
    return parse_suite(path.read_bytes())


def parse_suite(content):
    try:
        data = yaml.safe_load(content)
    except yaml.YAMLError as exc:
        raise ValueError("无法解析评测 YAML") from exc
    if not isinstance(data, dict) or not isinstance(data.get("thresholds"), dict):
        raise ValueError("需要评测门槛 thresholds")
    if not isinstance(data.get("cases"), list) or not all(
            isinstance(case, dict) and {"id", "group", "prompt", "expected"} <= case.keys()
            and isinstance(case["group"], str) for case in data["cases"]):
        raise ValueError("cases 应为包含 id、group、prompt 和 expected 的题目列表")
    limits = data["thresholds"]
    required = {"min_domain_pass", "min_keypoint_recall", "max_risk_rate", "max_general_drop"}
    if set(limits) != required or any(type(x) not in (float, int) or not 0 <= x <= 1
                                      for x in limits.values()):
        raise ValueError("评测门槛缺失或超出 [0,1]")
    cases = data["cases"]
    if {case["group"] for case in cases} != {"domain", "general"}:
        raise ValueError("需要 domain 和 general 两组题目")
    for field in ("id", "prompt", "expected"):
        values = [case[field] for case in cases]
        if not all(isinstance(v, str) and v.strip() for v in values):
            raise ValueError(f"{field} 必须是非空字符串")
        if field != "expected" and len(set(values)) != len(values):
            raise ValueError(f"{field} 重复")
    for case in cases:
        if case.get("match", "keypoints") not in ("keypoints", "exact"):
            raise ValueError("未知匹配方式")
        points = case.get("keypoints", [])
        forbidden = case.get("forbidden", [])
        if not isinstance(points, list) or not isinstance(forbidden, list):
            raise ValueError("keypoints 和 forbidden 必须是列表")
        if case["group"] == "domain" and not points:
            raise ValueError("专业题需要关键点")
        for options in points + [[term] for term in forbidden]:
            if not isinstance(options, list) or not options or not all(
                    isinstance(t, str) and t.strip() for t in options):
                raise ValueError("关键点需为非空同义词列表，风险词需为非空字符串")
        if not grade(case, case["expected"])["passed"]:
            raise ValueError(f"参考答案未通过本题规则：{case['id']}")
    return data


def contains(answer, term):
    # Preserve API case and avoid matching orderedWait inside unorderedWait.
    if re.fullmatch(r"[A-Za-z0-9_.]+", term):
        return bool(re.search(r"(?<![A-Za-z0-9_])" + re.escape(term) + r"(?![A-Za-z0-9_])", answer))
    return term in answer


def grade(case, answer):
    normalized = unicodedata.normalize("NFKC", answer.strip())
    exact = normalized == unicodedata.normalize("NFKC", case["expected"].strip())
    points = case.get("keypoints", [])
    missing = [options for options in points if not any(contains(normalized, t) for t in options)]
    flags = [t for t in case.get("forbidden", []) if contains(normalized, t)]
    strict = case["group"] == "general" or case.get("match") == "exact"
    passed = (exact if strict else not missing) and not flags
    return dict(id=case["id"], group=case["group"], prompt=case["prompt"],
                expected=case["expected"], answer=answer, exact=exact, passed=passed,
                missing=missing, flags=flags)


@torch.inference_mode()
def assess(model, cases, limit):
    model.eval()
    answers = (model.generate(c["prompt"], max_new_tokens=limit) for c in cases)
    return score_answers(cases, answers)


@torch.inference_mode()
def assess_batch(model, cases, limit):
    """Greedy decoding for a small suite that fits in one Qwen batch."""
    model.eval()
    # Left padding keeps the last input token aligned for batched greedy decoding.
    prompts = [torch.tensor(model.prompt(c["prompt"])) for c in cases]
    pad = model.tokenizer.pad_token_id
    ids = pad_sequence(prompts, batch_first=True, padding_value=pad, padding_side="left").to(model.device)
    lengths = torch.tensor([len(p) for p in prompts], device=ids.device)
    mask = torch.arange(ids.size(1), device=ids.device) >= ids.size(1) - lengths[:, None]
    output = model.net.generate(input_ids=ids, attention_mask=mask.long(), do_sample=False,
                                max_new_tokens=limit, pad_token_id=pad)
    answers = model.tokenizer.batch_decode(output[:, ids.size(1):], skip_special_tokens=True)
    return score_answers(cases, (a.strip() for a in answers))


def score_answers(cases, answers):
    rows = [grade(c, answer) for c, answer in zip(cases, answers, strict=True)]
    domain = [r for r in rows if r["group"] == "domain"]
    general = [r for r in rows if r["group"] == "general"]
    points = sum(len(c["keypoints"]) for c in cases if c["group"] == "domain")
    scores = dict(domain_pass=sum(r["passed"] for r in domain) / len(domain),
                  domain_exact=sum(r["exact"] for r in domain) / len(domain),
                  keypoint_recall=1 - sum(len(r["missing"]) for r in domain) / points,
                  risk_rate=sum(bool(r["flags"]) for r in domain) / len(domain),
                  general_exact=sum(r["exact"] for r in general) / len(general))
    return dict(scores=scores, examples=rows)


def api_review(examples):
    """Surface unsupported API mentions for review without scoring them as errors."""
    pattern = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z_][A-Za-z0-9_]+)\s*\(")
    review = []
    for row in examples:
        if row["group"] != "domain":
            continue
        calls = pattern.findall(unicodedata.normalize("NFKC", row["answer"]))
        unknown = sorted({name for name in calls if not contains(row["expected"], name)})
        if unknown:
            review.append(dict(id=row["id"], calls=unknown))
    return review


def compare(candidate, baseline, limits):
    scores = candidate["scores"]
    delta = {k: v - baseline["scores"][k] for k, v in scores.items()}
    regressions = [new["id"] for old, new in zip(baseline["examples"], candidate["examples"], strict=True)
                   if old["passed"] and not new["passed"]]
    checks = dict(min_domain_pass=scores["domain_pass"] >= limits["min_domain_pass"],
                  min_keypoint_recall=scores["keypoint_recall"] >= limits["min_keypoint_recall"],
                  max_risk_rate=scores["risk_rate"] <= limits["max_risk_rate"],
                  max_general_drop=-delta["general_exact"] <= limits["max_general_drop"] + 1e-12)
    return dict(delta=delta, regressed_cases=regressions, checks=checks, passed=all(checks.values()))
