from pathlib import Path

import torch

from ..models.modeling import AutoModel
from ..tokenizer.tokenizer import ANSWER, BOS, EOS, decode, encode, prompt_ids


class LLM:
    def __init__(self, path, *, device="cpu"):
        folder = Path(path)
        self.model = AutoModel.from_config(folder / "config.yaml")
        checkpoint = torch.load(folder / "model.pt", weights_only=True, map_location="cpu")
        self.model.load_state_dict(checkpoint["weights"])
        self.model.to(device).eval()
        self.device = device
        self.is_chat = checkpoint["is_chat"]

    @torch.inference_mode()
    def generate(self, prompt: str, *, max_new_tokens=128) -> str:
        """贪心解码，仅返回新增内容。每个普通 token 对应一个字节。"""
        ids = prompt_ids(prompt) if self.is_chat else [BOS, *encode(prompt)]
        limit = self.model.config.max_length
        if len(ids) > limit:
            raise ValueError("提示词超出 max_length")
        result = []
        for _ in range(min(max_new_tokens, limit - len(ids) + 1)):
            logits = self.model(torch.tensor([ids], device=self.device))[0, -1]
            logits[[BOS, ANSWER]] = -torch.inf
            # EOS 可终止生成，其他控制符不应出现在正文中。
            token = logits.argmax().item()
            if token == EOS:
                break
            result.append(token)
            ids.append(token)
        return decode(result)
