"""Qwen3 原生分词与 PEFT 适配器。按需导入可选依赖。"""

from pathlib import Path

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
        messages = question if isinstance(question, list) else [{"role": "user", "content": question}]
        return self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True,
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

    def generate_tokens(self, question, *, max_new_tokens=64, **options):
        from ..inference.llm import LLM

        yield from LLM(self).generate_tokens(question, max_new_tokens=max_new_tokens, **options)

    def stream(self, question, *, max_new_tokens=64, **options):
        from ..inference.llm import LLM

        yield from LLM(self).stream(question, max_new_tokens=max_new_tokens, **options)

    def generate(self, question, **options):
        return "".join(self.stream(question, **options)).strip()
