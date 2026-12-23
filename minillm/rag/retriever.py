import math
import re
from collections import Counter
from pathlib import Path

from .reranker import rerank


def terms(text):
    words = re.findall(r"[a-z0-9_]+|[一-鿿]+", text.casefold())
    for word in words:
        if word.isascii():
            yield word
        else:
            yield from word
            yield from (word[i:i+2] for i in range(len(word)-1))


def vector(counts, idf):
    weights = {t: n * idf[t] for t, n in counts.items() if t in idf}
    norm = math.hypot(*weights.values())
    return {t: v / norm for t, v in weights.items()}


class RAG:
    def __init__(self, llm, *, chunk_size=160, overlap=16):
        if not 0 <= overlap < chunk_size:
            raise ValueError("需要 0 <= overlap < chunk_size")
        self.llm = llm
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.documents = []
        self.index = []

    def add_documents(self, path):
        root = Path(path)
        if not root.exists():
            raise FileNotFoundError(root)
        files = sorted(root.rglob("*")) if root.is_dir() else [root]
        self.index.clear()
        for file in files:
            if not file.is_file() or file.suffix.lower() not in {".md", ".txt"}:
                continue
            text = file.read_text(encoding="utf-8").strip()
            for offset in range(0, len(text), self.chunk_size - self.overlap):
                chunk = text[offset:offset + self.chunk_size]
                if chunk.strip():
                    self.documents.append(dict(source=str(file), offset=offset, text=chunk))
                if offset + self.chunk_size >= len(text):
                    break

    def build_index(self):
        counts = [Counter(terms(d["text"])) for d in self.documents]
        df = Counter(t for c in counts for t in c)
        if not df:
            raise ValueError("未找到可索引的 TXT 或 Markdown 内容")
        self.idf = {t: math.log((len(counts) + 1) / (n + 0.5)) for t, n in df.items()}
        self.avg_length = sum(c.total() for c in counts) / len(counts)
        self.index = [(c, vector(c, self.idf)) for c in counts]

    def retrieve(self, question, *, top_k=3):
        if not self.index:
            raise RuntimeError("请先调用 build_index()")
        if top_k < 1 or not question.strip():
            raise ValueError("问题不能为空且 top_k 必须为正")
        query = vector(Counter(terms(question)), self.idf)
        hits = []
        for doc, (counts, vec) in zip(self.documents, self.index):
            cosine = sum(w * vec.get(t, 0) for t, w in query.items())
            if cosine:
                length_factor = 1.2 * (0.25 + 0.75 * counts.total() / self.avg_length)
                bm25 = sum(self.idf[t] * counts[t] * 2.2 / (counts[t] + length_factor)
                           for t in query)
                hits.append(dict(doc, score=(cosine + bm25 / (1 + bm25)) / 2))
        return rerank(question, hits)[:top_k]

    def query(self, question, *, top_k=3, max_new_tokens=64, extractive=False, **options):
        hits = self.retrieve(question, top_k=top_k)
        if not hits:
            return {"answer": "未检索到相关资料。", "sources": []}
        if extractive:
            return {"answer": hits[0]["text"], "sources": hits[:1]}
        suffix = f"\n问题：{question}\n回答："
        prompt = "资料："
        budget = (self.llm.model.config.max_length - max_new_tokens
                  - len((prompt + suffix).encode()) - 2)
        sources = []
        for hit in hits:
            if budget <= 0:
                break
            snippet = hit["text"].encode()[:budget].decode(errors="ignore")
            if not snippet:
                break
            sources.append(dict(hit, text=snippet))
            prompt += snippet + "\n"
            budget -= len(snippet.encode()) + 1
        if not sources:
            raise ValueError("上下文不足，请缩短问题或减少 max_new_tokens")
        answer = self.llm.generate(prompt + suffix, max_new_tokens=max_new_tokens, **options)
        return {"answer": answer, "sources": sources}
