# MiniLLM

在 Python 3.10+ 环境中，从仓库根目录运行以下命令。

```bash
python -m pip install -e .
python examples/train.py
python -m unittest discover -s tests
```

## 统一接口

```python
from minillm import AutoModel, Trainer, LLM

model = AutoModel.from_config("configs/model/mini.yaml")
trainer = Trainer(model)
trainer.pretrain("data/pretrain")
trainer.sft("data/sft", use_lora=True)
trainer.save("outputs/my-model")
llm = LLM("outputs/my-model")
print(llm.generate("请解释 Flink Checkpoint 的工作原理"))
```

训练方法接受文件或目录，默认训练一轮，返回最后一轮的平均损失。
预训练读取 UTF-8 TXT 或含 `text` 字段的 JSONL。
微调读取含 `prompt` 和 `response` 字段的 JSONL，仅对回答和结束符计算损失。
LoRA 在微调结束后自动合并。保存目录包含模型配置与推理权重，不含优化器状态。

样例脚本对单条文本预训练 50 轮，对单条问答微调 150 轮，用于演示记忆训练样本。
默认一轮通常会产生乱码。模型按 UTF-8 字节编码，默认上下文为 256 个 token，
含控制符。生成采用贪心解码，默认最多生成 128 个字节。
