"""Watch the registry without blocking HTTP admission during model loading."""
import sqlite3
import threading
from contextlib import closing
from pathlib import Path

from .. import registry, services
from .batching import Batcher
from .engine import LLMEngine


def target(path):
    # Poll only the deployment pointer. Hashing large weights is reserved for changes.
    with closing(sqlite3.connect(Path(path).as_uri() + "?mode=ro", uri=True)) as db:
        name = registry.active(db)
        if not name:
            raise ValueError("注册表尚未激活模型")
        return name


def load(spec, device, version=None):
    model = spec["model"]
    if version:
        model = registry.resolve("@" + version, spec["registry"])
    engine = LLMEngine(model, device=device, max_num_seqs=spec["max_num_seqs"],
                       max_num_batched_tokens=spec["max_num_batched_tokens"])
    if version:
        engine.add_request("warmup", "a", max_tokens=1)
        while engine.has_unfinished_requests():
            engine.step()
    return engine


class Deployment:
    def __init__(self, folder, state, device):
        self.folder = folder
        self.state = state
        self.spec = state["config"]
        self.device = device
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.draining = None
        self.watcher = None
        self.version = target(self.spec["registry"]) if "registry" in self.spec else None
        engine = load(self.spec, device, self.version)
        self.batcher = Batcher(engine, self.spec["max_requests"])
        if self.version:
            state["deployment"] = dict(status="ready", version=self.version, target=self.version)

    def start(self):
        if self.version:
            self.watcher = threading.Thread(target=self._watch, name="deployment")
            self.watcher.start()

    def close(self):
        self.stop.set()
        if self.watcher:
            self.watcher.join()
        self.batcher.close()

    def health(self):
        with self.lock:
            result = self.batcher.health()
            if self.draining:
                previous = self.draining.health()
                for key in ("running", "queued"):
                    result[key] += previous[key]
                result["busy"] |= previous["busy"]
            if self.version:
                result["version"] = self.version
            return result

    def submit(self, rid, params, prompt_for):
        with self.lock:
            if self.draining:
                stats = self.health()
                if stats["running"] + stats["queued"] >= self.spec["max_requests"]:
                    return None
            prompt = prompt_for(self.batcher.engine.runner.qwen)
            return self.batcher.submit(rid, prompt, params)

    def report(self, status, name, **extra):
        info = dict(status=status, version=self.version, target=name, **extra)
        if self.state.get("deployment") != info:
            self.state["deployment"] = info
            services.publish(self.folder, self.state)

    def refresh(self):
        name = None
        try:
            name = target(self.spec["registry"])
            if name != self.version:
                self.report("loading", name)
                engine = load(self.spec, self.device, name)
                # Serialize the final pointer check and swap with registry.switch.
                with registry.database(self.spec["registry"]) as db:
                    if self.stop.is_set() or registry.active(db) != name:
                        return
                    with self.lock:
                        new = Batcher(engine, self.spec["max_requests"])
                        self.draining, self.batcher = self.batcher, new
                        self.version = name
                try:
                    self.report("draining", name)
                finally:
                    self.draining.close()
                    with self.lock:
                        self.draining = None
            self.report("ready", name)
        except Exception as exc:
            self.report("failed", name, error=str(exc))

    def _watch(self):
        while not self.stop.wait(5 if self.state["deployment"]["status"] == "failed" else 1):
            self.refresh()
