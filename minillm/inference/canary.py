"""One candidate observation window. Calls are serialized by Deployment.lock."""
from math import ceil
from time import monotonic


class Canary:
    def __init__(self, name, batcher, policy, lock):
        self.name = name
        self.batcher = batcher
        self.policy = policy
        self.lock = lock
        self.credit = 0
        self.admitted = 0
        self.pending = 0
        self.latencies = []
        self.errors = 0
        self.reason = None

    def select(self):
        if self.reason or self.pending + len(self.latencies) >= self.policy["samples"]:
            return False
        self.credit += self.policy["percent"]
        if self.credit < 100:
            return False
        self.credit -= 100
        return True

    def submit(self, rid, prompt, params):
        start = monotonic()

        def complete(result):
            elapsed = (monotonic() - start) * 1000
            with self.lock:
                self.pending -= 1
                if result is None or isinstance(result, ValueError):
                    return
                if isinstance(result, Exception):
                    self.errors += 1
                    self.reason = "inference_error"
                else:
                    self.latencies.append(elapsed)
                    limit = self.policy["max_p95_ms"]
                    if self.ready and limit and self.p95 > limit:
                        self.reason = "p95_exceeded"

        request = self.batcher.submit(rid, prompt, params, on_complete=complete)
        if request:
            self.pending += 1
            self.admitted += 1
        return request

    @property
    def ready(self):
        return len(self.latencies) >= self.policy["samples"]

    @property
    def p95(self):
        n = len(self.latencies)
        return sorted(self.latencies)[ceil(n * .95) - 1] if n else None

    def summary(self):
        return dict(self.policy, candidate=self.name, admitted=self.admitted, pending=self.pending,
                    succeeded=len(self.latencies), errors=self.errors, p95_ms=self.p95, reason=self.reason)
