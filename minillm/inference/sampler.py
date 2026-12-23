import torch

from ..tokenizer.tokenizer import ANSWER, BOS


def sample(logits, temperature, top_k, top_p):
    if not temperature >= 0 or not 0 < top_p <= 1 or top_k < 0:
        raise ValueError("需要 temperature >= 0，top_k >= 0，0 < top_p <= 1")
    logits[[BOS, ANSWER]] = -torch.inf
    if temperature == 0:
        return logits.argmax().item()
    values, indices = logits.sort(descending=True)
    if top_k:
        values = values[:top_k]
    probs = (values / temperature).softmax(0)
    probs[probs.cumsum(0) - probs >= top_p] = 0
    return indices[torch.multinomial(probs, 1)].item()
