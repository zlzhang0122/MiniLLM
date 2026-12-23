import torch

from ..tokenizer.tokenizer import ANSWER, BOS
from .sampling_params import SamplingParams


class Sampler:
    def __init__(self, banned=()):
        self.banned = tuple(banned)

    def draw(self, logits, params, history=(), generator=None):
        scores = logits.float().clone()
        if self.banned:
            scores[list(self.banned)] = -torch.inf
        if history and (params.repetition_penalty != 1 or params.frequency_penalty
                        or params.presence_penalty):
            ids, counts = torch.tensor(history, device=scores.device).unique(return_counts=True)
            values = scores[ids]
            penalty = params.repetition_penalty
            adjusted = torch.where(values < 0, values * penalty, values / penalty)
            scores[ids] = adjusted - counts * params.frequency_penalty - params.presence_penalty
        if params.temperature == 0:
            return scores.argmax().item()
        if params.top_k:
            values, indices = scores.topk(min(params.top_k, scores.numel()))
        elif params.top_p < 1:
            values, indices = scores.sort(descending=True)
        else:
            values, indices = scores, None
        probs = ((values - values.max()) / params.temperature).softmax(0)
        if params.top_p < 1:
            probs[probs.cumsum(0) - probs >= params.top_p] = 0
        choice = torch.multinomial(probs, 1, generator=generator)
        return (choice if indices is None else indices[choice]).item()

    def batch(self, logits, sequences):
        if all(s.params.temperature == 0 and s.params.repetition_penalty == 1
               and not s.params.frequency_penalty and not s.params.presence_penalty
               for s in sequences):
            if self.banned:
                logits = logits.clone()
                logits[:, list(self.banned)] = -torch.inf
            return logits.argmax(dim=-1).tolist()
        return [self.draw(row, s.params, s.tokens, s.generator)
                for row, s in zip(logits, sequences, strict=True)]


def sample(logits, temperature, top_k, top_p):
    params = SamplingParams(temperature=temperature, top_k=top_k, top_p=top_p)
    return Sampler((BOS, ANSWER)).draw(logits, params)
