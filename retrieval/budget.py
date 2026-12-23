"""Durable preflight reservations for paid corpus embedding requests."""
from __future__ import annotations

import json
from pathlib import Path
import threading
import uuid
import os


class EmbeddingBudgetExceeded(RuntimeError):
    pass


class EmbeddingBudget:
    def __init__(self, path, maximum_cny, rate_per_million):
        if maximum_cny is None or rate_per_million is None or maximum_cny <= 0 or rate_per_million <= 0:
            raise ValueError("Corpus embedding requires a positive budget and configured token price")
        self.path = Path(path)
        self.maximum = maximum_cny
        self.rate = rate_per_million
        self.lock = threading.Lock()
        self.reservations = {}
        self.settlements = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                row = json.loads(line)
                target = self.reservations if row["type"] == "reserve" else self.settlements
                target[row["reservation_id"]] = row

    def _append(self, row):
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def consumed(self):
        return sum(self.settlements.get(rid, row)["cost_upper_cny"] for rid, row in self.reservations.items())

    def reserve(self, kind, payload):
        if kind != "embedding":
            raise ValueError("Corpus budget only applies to embedding requests")
        values = payload["input"]
        texts = values["texts"] if isinstance(values, dict) else values
        # UTF-8 byte count conservatively bounds byte-BPE tokens, with headroom for service templates.
        upper_tokens = sum(len(text.encode("utf-8")) + 256 for text in texts)
        upper_cost = upper_tokens * self.rate / 1e6
        with self.lock:
            if self.consumed() + upper_cost > self.maximum:
                raise EmbeddingBudgetExceeded("Corpus embedding budget reached; completed vectors are saved")
            row = {"type": "reserve", "reservation_id": uuid.uuid4().hex, "model": payload["model"],
                   "upper_input_tokens": upper_tokens, "price_cny_per_million": self.rate,
                   "cost_upper_cny": upper_cost}
            self._append(row)
            self.reservations[row["reservation_id"]] = row
            return row["reservation_id"]

    def settle(self, reservation_id, event):
        with self.lock:
            reservation = self.reservations[reservation_id]
            usage = event.get("usage") or {}
            tokens = usage.get("prompt_tokens", usage.get("input_tokens", usage.get("total_tokens")))
            known = type(tokens) is int and tokens >= 0
            # Failed/in-flight requests retain their full reservation rather than assuming free retries.
            cost = tokens * reservation["price_cny_per_million"] / 1e6 if known else reservation["cost_upper_cny"]
            row = {"type": "settle", "reservation_id": reservation_id, "actual_usage_known": known,
                   "input_tokens": tokens if known else None, "cost_upper_cny": cost}
            self._append(row)
            self.settlements[reservation_id] = row

    def summary(self):
        with self.lock:
            return {"maximum_cny": self.maximum, "accounted_cost_upper_cny": self.consumed(),
                    "reservations": len(self.reservations), "settled_requests": len(self.settlements),
                    "note": "Gross estimate at configured price. Failed/unsettled requests retain conservative reservations; free quotas and discounts are ignored."}
