"""转换标准无偏置 Hugging Face LlamaForCausalLM 的参数名。"""


def local_name(name):
    if name.startswith("model.layers."):
        return "blocks." + name.removeprefix("model.layers.")
    return {
        "model.embed_tokens.weight": "tokens.weight",
        "model.norm.weight": "norm.weight",
        "lm_head.weight": "head.weight",
    }[name]


def load_hf_weights(model, state_dict):
    try:
        converted = {local_name(k): v for k, v in state_dict.items()}
    except KeyError as error:
        raise ValueError(f"不支持的 LLaMA 权重名称 {error}") from error
    return model.load_state_dict(converted, strict=True)
