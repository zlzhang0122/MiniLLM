"""Qwen3 原生分词与 PEFT 适配器。按需导入可选依赖。"""

from pathlib import Path

import torch
from torch import nn


class Qwen3(nn.Module):
    def __init__(self, path, *, device="cpu", base_model=None):
        super().__init__()
        from transformers import AutoModelForCausalLM, AutoTokenizer

        adapter = (Path(path) / "adapter_config.json").exists()
        if adapter:
            from peft import PeftConfig, PeftModel
            base = base_model or PeftConfig.from_pretrained(path).base_model_name_or_path
        else:
            base = path
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        model = AutoModelForCausalLM.from_pretrained(str(base), use_safetensors=True)
        if model.config.model_type != "qwen3":
            raise ValueError("该后端只支持 Qwen3")
        self.net = PeftModel.from_pretrained(model, path, is_trainable=True) if adapter else model
        self.net.to(device).eval()
        self.device = device
        self.context_length = model.config.max_position_embeddings

    def prompt(self, question):
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], add_generation_prompt=True,
            enable_thinking=False, tokenize=True)

    def example(self, record, sft):
        t = self.tokenizer
        prefix = self.prompt(record[0]) if sft else []
        target = t.encode(record[-1], add_special_tokens=False) + [t.eos_token_id]
        ids = prefix + target
        if len(ids) > self.net.config.max_position_embeddings:
            raise ValueError("训练样本超过 Qwen3 上下文")
        return ids[:-1], ([-100] * len(prefix) + target)[1:]

    def enable_lora(self, rank, alpha):
        from peft import LoraConfig, PeftModel, get_peft_model

        if isinstance(self.net, PeftModel):
            current = self.net.peft_config["default"]
            if (current.r, current.lora_alpha) != (rank, alpha):
                raise ValueError("继续训练需沿用现有 LoRA rank 和 alpha")
            return
        config = LoraConfig(task_type="CAUSAL_LM", r=rank, lora_alpha=alpha,
                            target_modules=["q_proj", "v_proj"])
        self.net = get_peft_model(self.net, config)

    def forward(self, ids):
        return self.net(input_ids=ids, use_cache=False).logits

    def save(self, folder):
        self.net.save_pretrained(folder, safe_serialization=True)
        self.tokenizer.save_pretrained(folder)

    def generate_tokens(self, question, *, max_new_tokens=64, temperature=0.0,
                        top_k=0, top_p=1.0, use_cache=True):
        from transformers import TopKLogitsWarper, TopPLogitsWarper

        ids = torch.tensor([self.prompt(question)], device=self.device)
        if ids.size(1) + max_new_tokens > self.context_length or max_new_tokens < 0:
            raise ValueError("生成长度无效或超出 Qwen3 上下文")
        if temperature < 0 or not 0 < top_p <= 1 or top_k < 0:
            raise ValueError("采样参数无效")
        self.eval()
        past = None
        eos = self.net.generation_config.eos_token_id
        stops = eos if isinstance(eos, list) else [eos]
        for _ in range(max_new_tokens):
            with torch.inference_mode():
                out = self.net(input_ids=ids, past_key_values=past, use_cache=use_cache)
                scores = out.logits[:, -1]
                if temperature:
                    scores = scores / temperature
                    if top_k:
                        scores = TopKLogitsWarper(top_k)(ids, scores)
                    if top_p < 1:
                        scores = TopPLogitsWarper(top_p)(ids, scores)
                    token = torch.multinomial(scores.softmax(-1), 1)
                else:
                    token = scores.argmax(dim=-1, keepdim=True)
                value = token.item()
                if value in stops:
                    break
                past = out.past_key_values
                ids = token if use_cache else torch.cat((ids, token), dim=1)
            yield value

    def stream(self, question, **options):
        pending = []
        for token in self.generate_tokens(question, **options):
            pending.append(token)
            text = self.tokenizer.decode(pending, skip_special_tokens=True)
            if text and not text.endswith("�"):
                yield text
                pending.clear()
        if pending:
            yield self.tokenizer.decode(pending, skip_special_tokens=True)

    def generate(self, question, **options):
        return "".join(self.stream(question, **options)).strip()
