"""Route HTTP requests through a single owner of the continuous batching engine."""
import threading
import traceback


class Request:
    def __init__(self, prompt, params):
        self.prompt = prompt
        self.params = params
        self.prompt_tokens = None
        self.cancelled = threading.Event()
        self.ready = threading.Condition()
        self.latest = None

    def publish(self, result):
        # Outputs contain the full prefix. Slow clients only need the latest snapshot.
        with self.ready:
            self.latest = result
            self.ready.notify()

    def receive(self):
        with self.ready:
            self.ready.wait_for(lambda: self.latest is not None)
            result, self.latest = self.latest, None
        if isinstance(result, Exception):
            raise result
        return result


class Batcher:
    def __init__(self, engine, capacity):
        self.engine = engine
        self.capacity = capacity
        self.changed = threading.Condition()
        self.requests = {}
        self.running = 0
        self.closed = False
        self.worker = threading.Thread(target=self._run, name="inference")
        self.worker.start()

    def submit(self, rid, prompt, params, on_complete=None):
        with self.changed:
            if self.closed or len(self.requests) >= self.capacity:
                return None
            request = self.requests[rid] = Request(prompt, params)
            request.on_complete = on_complete
            self.changed.notify()
            return request

    def health(self):
        with self.changed:
            count = len(self.requests)
            return dict(busy=bool(count), running=self.running, queued=count - self.running,
                        capacity=self.capacity)

    def close(self):
        with self.changed:
            self.closed = True
            self.changed.notify()
        self.worker.join()

    def _run(self):
        while True:
            with self.changed:
                self.changed.wait_for(lambda: self.requests or self.closed)
                if not self.requests:
                    return
                batch = self.requests.copy()
            self._step(batch)
            del batch

    def _step(self, batch):
        done = {}
        for rid, request in batch.items():
            if request.cancelled.is_set():
                self.engine.abort_request(rid)
                done[rid] = None
            elif request.prompt_tokens is None:
                try:
                    request.prompt_tokens = self.engine.add_request(rid, request.prompt, request.params)
                except Exception as exc:
                    done[rid] = exc
        if self.engine.has_unfinished_requests():
            try:
                for result in self.engine.step():
                    if result.finished:
                        done[result.request_id] = result
                    else:
                        batch[result.request_id].publish(result)
            except Exception:
                traceback.print_exc()
                for rid in batch:
                    if rid not in done:
                        self.engine.abort_request(rid)
                        done[rid] = RuntimeError("推理失败")
        with self.changed:
            for rid in done:
                del self.requests[rid]
            self.running = len(self.engine.scheduler.running)
        for rid, result in done.items():
            # Call outside the queue lock so admission and completion cannot deadlock.
            if batch[rid].on_complete:
                batch[rid].on_complete(result)
            if result is not None:
                batch[rid].publish(result)
