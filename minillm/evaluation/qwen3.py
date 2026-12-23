import torch
import torch.nn.functional as F

from ..data.dataset import records


@torch.inference_mode()
def evaluate(model, path, limit):
    model.eval()
    results = []
    loss = tokens = 0
    for record in records(path, True):
        x, y = model.example(record, True)
        logits = model(torch.tensor([x], device=model.device))[0]
        target = torch.tensor(y, device=model.device)
        loss += F.cross_entropy(logits, target, reduction="sum").item()
        tokens += (target != -100).sum().item()
        question, expected = record
        answer = model.generate(question, max_new_tokens=limit)
        results.append(dict(question=question, expected=expected, answer=answer))
    if not tokens:
        raise ValueError("没有可用的问答样本")
    exact = sum(row["answer"] == row["expected"] for row in results)
    return dict(answer_loss=loss / tokens, exact_match=exact / len(results), examples=results)
