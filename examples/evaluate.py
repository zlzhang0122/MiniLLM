from minillm import Evaluator, RAG

evaluator = Evaluator("outputs/my-model")
rag = RAG(evaluator.llm)
rag.add_documents("data/documents")
rag.build_index()
question = "请解释 Flink Checkpoint 的工作原理"
print("原文摘录", rag.query(question, top_k=1, extractive=True))
print("Recall@1", evaluator.recall_at_k(rag, [(question, ["data/documents/flink.txt"])], k=1))
print("训练样本困惑度", evaluator.perplexity("data/pretrain"))
print("训练样本准确率", evaluator.accuracy("data/sft"))
print(evaluator.benchmark(question))
