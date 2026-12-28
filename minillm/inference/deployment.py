"""Watch the registry without blocking HTTP admission during model loading."""
import sqlite3
import threading
from contextlib import closing
from pathlib import Path

from .. import registry, services
from .batching import Batcher
from .canary import Canary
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
        self.trial = None
        previous = state.get("deployment", {}) if "canary" in self.spec else {}
        self.blocked = previous.get("target") if previous.get("status") == "rolled_back" else None
        self.version = previous.get("version")
        if not self.version and "registry" in self.spec:
            self.version = target(self.spec["registry"])
        engine = load(self.spec, device, self.version)
        self.batcher = Batcher(engine, self.spec["max_requests"])
        if self.version and not previous:
            state["deployment"] = dict(status="ready", version=self.version, target=self.version)

    def start(self):
        if self.version:
            self.watcher = threading.Thread(target=self._watch, name="deployment")
            self.watcher.start()

    def close(self):
        self.stop.set()
        if self.watcher:
            self.watcher.join()
        if self.trial:
            self.trial.batcher.close()
        self.batcher.close()

    def health(self):
        with self.lock:
            result = self.batcher.health()
            other = self.trial.batcher if self.trial else self.draining
            if other:
                previous = other.health()
                for key in ("running", "queued"):
                    result[key] += previous[key]
                result["busy"] |= previous["busy"]
            if self.version:
                result["version"] = self.version
                if self.trial:
                    result["canary"] = self.trial.summary()
                elif self.blocked:
                    result["rolled_back"] = self.blocked
            return result

    def submit(self, rid, params, prompt_for):
        with self.lock:
            other = self.trial.batcher if self.trial else self.draining
            if other:
                stats, extra = self.batcher.health(), other.health()
                if sum(s["running"] + s["queued"] for s in (stats, extra)) >= self.spec["max_requests"]:
                    return None
            if self.trial and self.trial.select():
                prompt = prompt_for(self.trial.batcher.engine.runner.qwen)
                request = self.trial.submit(rid, prompt, params)
                version = self.trial.name
            else:
                prompt = prompt_for(self.batcher.engine.runner.qwen)
                request = self.batcher.submit(rid, prompt, params)
                version = self.version
            if request:
                request.version = version
            return request

    def report(self, status, name, **extra):
        info = dict(status=status, version=self.version, target=name, **extra)
        if self.state.get("deployment") != info:
            self.state["deployment"] = info
            services.publish(self.folder, self.state)

    def drain(self, name, status="draining", **extra):
        try:
            self.report(status, name, **extra)
        finally:
            self.draining.close()
            with self.lock:
                self.draining = None

    def observe(self, name):
        trial = self.trial
        with self.lock:
            metrics = trial.summary()
        if name == trial.name and not metrics["reason"] and metrics["succeeded"] < metrics["samples"]:
            self.report("canary", name, canary=metrics)
            return
        with registry.database(self.spec["registry"]) as db:
            if self.stop.is_set() or registry.active(db) != name:
                return
            with self.lock:
                self.trial = None
                if name == trial.name and not trial.reason:
                    self.draining, self.batcher = self.batcher, trial.batcher
                    self.version = name
                else:
                    self.draining = trial.batcher
                    if name == trial.name:
                        self.blocked = name
        if self.blocked:
            self.drain(name, "rolled_back", canary=metrics, error=trial.reason)
            self.report("rolled_back", name, canary=trial.summary(), error=trial.reason)
        else:
            self.drain(name, canary=metrics)
            if name == self.version:
                self.report("ready", name, canary=metrics)

    def refresh(self):
        name = None
        try:
            name = target(self.spec["registry"])
            if name == self.blocked:
                return
            self.blocked = None
            if self.trial:
                self.observe(name)
                return
            if name != self.version:
                self.report("loading", name)
                engine = load(self.spec, self.device, name)
                # Serialize the final pointer check and swap with registry.switch.
                with registry.database(self.spec["registry"]) as db:
                    if self.stop.is_set() or registry.active(db) != name:
                        return
                    with self.lock:
                        new = Batcher(engine, self.spec["max_requests"])
                        if "canary" in self.spec:
                            self.trial = Canary(name, new, self.spec["canary"], self.lock)
                            self.report("canary", name, canary=self.trial.summary())
                            return
                        self.draining, self.batcher = self.batcher, new
                        self.version = name
                self.drain(name)
            if self.state["deployment"]["status"] != "ready":
                self.report("ready", name)
        except Exception as exc:
            # A transient registry read failure must not erase a recorded rollback.
            if self.blocked:
                return
            self.report("failed", name, error=str(exc))

    def _watch(self):
        while not self.stop.wait(5 if self.state["deployment"]["status"] == "failed" else 1):
            self.refresh()
