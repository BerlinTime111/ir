"""Smooth corpus embedding traffic using provider token usage feedback."""
import threading
import time


class TokenPacer:
    def __init__(self, tokens_per_minute):
        self.rate = tokens_per_minute / 60
        self.ratio = 0.45
        self.next_start = time.monotonic()
        self.condition = threading.Condition()

    @staticmethod
    def input_bytes(payload):
        texts = payload["input"]
        texts = texts["texts"] if isinstance(texts, dict) else texts
        return sum(len(t.encode("utf-8")) for t in texts), len(texts)

    def acquire(self, payload):
        size, count = self.input_bytes(payload)
        with self.condition:
            while True:
                delay = self.next_start - time.monotonic()
                if delay <= 0:
                    expected = size * self.ratio + count * 32
                    self.next_start = time.monotonic() + expected / self.rate
                    return
                self.condition.wait(timeout=delay)

    def observe(self, event):
        with self.condition:
            if event.get("http_status") == 429:
                self.next_start = max(self.next_start, time.monotonic() + 65)
            else:
                usage = event.get("usage") or {}
                tokens = usage.get("prompt_tokens", usage.get("total_tokens"))
                size = event.get("input_bytes", 0)
                if type(tokens) is int and size > 0:
                    actual = min(1.0, max(.05, tokens / size))
                    self.ratio = .8 * self.ratio + .2 * actual
            self.condition.notify_all()
