from ..data.dataset import records


def accuracy(llm, path, **options):
    """忽略首尾空白后的整条回答匹配率。"""
    correct = total = 0
    for prompt, expected in records(path, True):
        correct += llm.generate(prompt, **options).strip() == expected.strip()
        total += 1
    if not total:
        raise ValueError("缺少问答样本")
    return correct / total


def recall_at_k(rag, cases, k=3):
    """cases 中每项是 (问题, 相关文档路径集合)。"""
    scores = []
    for question, paths in cases:
        expected = set(map(str, paths))
        if not expected:
            raise ValueError("相关文档不能为空")
        found = {hit["source"] for hit in rag.retrieve(question, top_k=k)}
        scores.append(len(found & expected) / len(expected))
    if not scores:
        raise ValueError("缺少检索评测样本")
    return sum(scores) / len(scores)
