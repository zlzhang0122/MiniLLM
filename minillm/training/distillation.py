"""Response-token distillation for MiniLLM models sharing the byte vocabulary."""

import torch
from torch.nn import functional as F


def distillation_loss(student, teacher, labels):
    """Equal weights for hard labels and teacher KL at temperature 1."""
    mask = labels != -100
    logits = student[mask]
    hard = F.cross_entropy(logits, labels[mask])
    soft = F.kl_div(logits.log_softmax(-1), teacher[mask].detach().softmax(-1),
                    reduction="batchmean")
    return (hard + soft) / 2
