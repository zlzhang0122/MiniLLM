from itertools import islice

import torch
from torch.nn.utils.rnn import pad_sequence


def batches(samples, batch_size, device):
    if batch_size < 1:
        raise ValueError("batch_size 必须为正整数")
    while batch := list(islice(samples, batch_size)):
        # 右侧填充不会影响因果注意力中的有效位置。
        inputs, targets = zip(*batch)
        yield (pad_sequence([torch.tensor(x) for x in inputs], batch_first=True).to(device),
               pad_sequence([torch.tensor(y) for y in targets], batch_first=True,
                            padding_value=-100).to(device))
