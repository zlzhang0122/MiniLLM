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

## 自研 Transformer 与数值对齐

`configs/model/mini.yaml` 默认使用两层 LLaMA 风格解码器。每层包含前置 RMSNorm、
RoPE、因果注意力、SwiGLU 和残差连接。4 个查询头共享 2 个 KV 头。
将 `num_kv_heads` 设为 1 可使用 MQA，设为 `num_heads` 可使用 MHA。
训练和推理共用注意力实现，缓存保留旋转后的键和原始值。
`LLM` 加载缺少 architecture 字段的旧检查点时走 legacy 路径。

安装可选依赖后，运行包含数值对齐的完整测试。未安装 Transformers 时，对齐测试会跳过。

```bash
python -m pip install -e '.[alignment]'
OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
```

测试在 CPU FP32 下使用随机初始化的 Hugging Face LlamaForCausalLM（eager 注意力），
无需下载权重。双方使用相同输入和参数，逐项检查 RoPE、RMSNorm、SwiGLU、
注意力、解码层、logits、移位交叉熵、参数梯度、一次 AdamW 更新和缓存解码。
绝对与相对容差均为 1e-5。参见 [对齐测试](tests/alignment/test_llama.py)。

若已有标准 Hugging Face LLaMA 实例 `hf_model` 和对应的输入 ID，可直接转换。

```python
from minillm.models import MiniLLM, ModelConfig

model = MiniLLM(ModelConfig.from_hf(hf_model.config))
model.load_hf_weights(hf_model.state_dict())
logits = model.eval()(input_ids)
```

仅支持无偏置、无注意力 dropout、无 RoPE 缩放、独立输出权重的标准 SiLU 架构。
转换处理模型参数，不转换分词器。自定义词表请使用对应分词器和张量接口。
自研模型的文本接口使用项目自带的 259 项字节词表。Qwen3 使用其原生分词器。

## Qwen3-0.6B 与 Flink 垂类训练

[数据说明](data/bigdata/README.md) · [训练配置](configs/training/qwen3.yaml) · [逐题对比](reports/qwen3-flink-sft.json)

在仓库根目录执行以下命令。原文已随项目提供，下载脚本只补齐缺失文档并校验摘要。
默认加载 Qwen/Qwen3-0.6B，可用 --model 指向本地的完整基座目录。

```bash
python -m pip install -e '.[qwen3]'
python scripts/download_flink.py
python -m minillm.data.builder
python scripts/train_qwen3.py --output outputs/qwen3-run
python scripts/evaluate_qwen3.py outputs/qwen3-run
python scripts/infer_qwen3.py 'Flink 如何选择状态后端？' --model outputs/qwen3-run
```

默认仅执行一轮 SFT。训练命令额外指定 --cpt 会先在全部训练文本上做 LoRA 继续预训练，
指定 --dpo 会在 SFT 后用偏好对训练。DPO 更新前计算固定参考模型的对数概率差。
使用新的输出目录可避免覆盖现有适配器。默认 CPU FP32，完整基座单独存放。
输出包含 PEFT 适配器、分词器和 metrics.json。若基座位置变化，在推理或评测时传入
`--base-model /path/to/Qwen3-0.6B`。

```python
from minillm import AutoModel, Trainer, LLM, Evaluator

model = AutoModel.from_pretrained("Qwen/Qwen3-0.6B")
trainer = Trainer(model)
trainer.sft("data/bigdata/sft/train.jsonl", use_lora=True, rank=8, alpha=16, batch_size=2)
trainer.save("outputs/flink-adapter")
llm = LLM("outputs/flink-adapter")
print(llm.generate("Flink 窗口如何增量聚合？", max_new_tokens=64))
```

使用原生聊天模板关闭思考模式，SFT 和 DPO 只对回答及结束符计分。
评测采用贪心生成，最多 32 个新 token。answer_loss 按参考答案 token 加权，
exact_match 比较去除首尾空白的字符串。逐题报告来自 CPU 上的单轮 SFT，
未加入 CPT 或 DPO。验证集与测试集各仅 6 题，部分输出被长度上限截断。
测试集损失从 6.585 降到 4.444，完全匹配均为 0/6，模型仍会编造方法名。
