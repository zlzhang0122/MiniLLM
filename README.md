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

## 检索与评估

运行训练示例后执行 `OMP_NUM_THREADS=1 python examples/evaluate.py`。

```python
from minillm import Evaluator, RAG

evaluator = Evaluator("outputs/my-model")
rag = RAG(evaluator.llm)
rag.add_documents("data/documents")
rag.build_index()
print(rag.retrieve("Flink Checkpoint", top_k=1))
print(rag.query("Flink Checkpoint", extractive=True))
print(rag.query("Flink Checkpoint", max_new_tokens=64))
print(evaluator.benchmark("你好"))
```

- 索引保存在内存中，支持 UTF-8 TXT 和 Markdown。分块按字符计数，默认长度 160、重叠 16。
  检索结合 TF-IDF 余弦相似度和 BM25，完整短语优先。添加文件后重新构建索引。
- 默认 query 将资料和问题拼入上下文，按字节截取资料，为输出预留空间。
  sources 列出提供给模型的片段。样例模型没有接受带资料的问答训练，生成可能乱码。
  extractive=True 直接返回排名第一的原文片段，跳过模型生成。
- loss 和 perplexity 接收预训练格式的验证集，按预测 token 计权，包含 EOS。
  accuracy 接收 SFT 格式的测试集，计算去掉首尾空白后的完全匹配率。
  recall_at_k 接收检索器与一组（问题，相关路径列表），按问题平均文档召回率。
  示例复用训练集，仅用于检查流程。评测泛化能力时请使用独立数据。
- benchmark 报告单次请求的吞吐量、首 token 延迟、后续平均 token 间隔和模型参数字节数。
  计时按字节 token 计算，不计 EOS。参数大小不包含运行时缓存和激活。

## 训练与生成选项

预训练和微调都支持 batch_size，默认 1。LoRA 可设置 rank 和 alpha，缩放系数为 alpha/rank。
推理默认启用逐层 KV 缓存，可传 use_cache=False 关闭。temperature=0 使用贪心解码，
正温度可配合 top_k 和 top_p 采样。stream 与 generate 共享参数。

```python
for text in llm.stream("你好", temperature=0.8, top_k=20, top_p=0.9):
    print(text, end="", flush=True)
```
