"""固定 UTF-8 字节词表，额外保留三个控制符。"""

BOS, EOS, ANSWER = 256, 257, 258
VOCAB_SIZE = 259


def encode(text: str) -> list[int]:
    return list(text.encode("utf-8"))


def prompt_ids(prompt: str) -> list[int]:
    return [BOS, *encode(prompt), ANSWER]


def decode(ids: list[int]) -> str:
    return bytes(ids).decode("utf-8", errors="replace")
