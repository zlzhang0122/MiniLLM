from .legacy import LegacyMiniLM
from .modeling import MiniLLM

MODELS = {"llama": MiniLLM, "legacy": LegacyMiniLM}
