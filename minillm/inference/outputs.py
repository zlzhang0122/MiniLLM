from dataclasses import dataclass


@dataclass(frozen=True)
class RequestOutput:
    request_id: str
    text: str
    token_ids: tuple[int, ...]
    finish_reason: str | None = None

    @property
    def finished(self):
        return self.finish_reason is not None
