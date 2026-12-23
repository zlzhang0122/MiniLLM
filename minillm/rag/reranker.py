def rerank(question, hits):
    """优先匹配完整短语，再比较混合检索得分。"""
    return sorted(hits, key=lambda h: (
        question.casefold() in h["text"].casefold(), h["score"]
    ), reverse=True)
