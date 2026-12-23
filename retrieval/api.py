from __future__ import annotations

import json
from http.client import HTTPException
import math
import os
import re
import socket
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np

from retrieval.settings import local_path


class QueryTimeout(TimeoutError):
    pass


class APIError(RuntimeError):
    pass


def redact(text, key=""):
    if key:
        text = str(text).replace(key, "[REDACTED]")
    return re.sub(r"sk-[A-Za-z0-9_-]+", "[REDACTED]", str(text))


def read_api_key(cfg, kind="default"):
    if kind == "chat" and (cfg.get("chat_api_key_env") or cfg.get("chat_api_key_file")):
        env_name = cfg.get("chat_api_key_env") or "DEEPSEEK_API_KEY"
        key = os.environ.get(env_name, "").strip()
        if not key and cfg.get("chat_api_key_file"):
            key = local_path(cfg["chat_api_key_file"]).read_text(encoding="utf-8-sig").strip()
        if not key or any(c.isspace() for c in key):
            raise ValueError(f"Provide one chat API key in {env_name} or the configured chat_api_key_file")
        return key
    key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if not key:
        key = local_path(cfg["api_key_file"]).read_text(encoding="utf-8-sig").strip()
    if not key or any(c.isspace() for c in key):
        raise ValueError("Provide one API key in DASHSCOPE_API_KEY or the configured key file")
    return key


class APIClient:
    def __init__(self, cfg, deadline=None, audit=None, budget=None, pacer=None):
        self.cfg = cfg
        self._keys = {}
        self.deadline = deadline
        self.audit = audit
        self.budget = budget
        self.pacer = pacer
        self.events = []

    def _key_for(self, kind):
        slot = "chat" if kind == "chat" else "default"
        if slot not in self._keys:
            self._keys[slot] = read_api_key(self.cfg, slot)
        return self._keys[slot]

    def remaining(self):
        remaining = math.inf if self.deadline is None else self.deadline - time.monotonic()
        if remaining <= 0:
            raise QueryTimeout("600-second query budget exhausted")
        return remaining

    def _emit(self, event):
        self.events.append(event)
        if self.budget and event.get("budget_reservation_id"):
            self.budget.settle(event["budget_reservation_id"], event)
        if self.pacer:
            self.pacer.observe(event)
        if self.audit:
            self.audit(event)

    def _post(self, kind, url, payload):
        # The key is only used in the HTTP header; payloads and audits never contain it.
        key = self._key_for(kind)
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        for attempt in range(self.cfg["max_retries"] + 1):
            if self.pacer:
                self.pacer.acquire(payload)
            timeout = min(self.cfg["request_timeout"], self.remaining())
            started = time.monotonic()
            event = {"kind": kind, "model": payload["model"], "attempt": attempt + 1,
                     "endpoint": url, "success": False, "usage": None}
            if self.budget:
                event["budget_reservation_id"] = self.budget.reserve(kind, payload)
            if self.pacer:
                event["input_bytes"] = self.pacer.input_bytes(payload)[0]
            retry = False
            try:
                req = Request(url, data=body, headers={"Authorization": "Bearer " + key,
                                                     "Content-Type": "application/json"})
                with urlopen(req, timeout=timeout) as response:
                    result = json.load(response)
                if result.get("code") or result.get("error"):
                    raise APIError(redact(str(result.get("message", result.get("error"))), key))
                event.update(success=True, usage=result.get("usage"),
                             request_id=result.get("request_id", result.get("id")))
                if kind == "chat" and result.get("choices"):
                    event["finish_reason"] = result["choices"][0].get("finish_reason")
                event["elapsed_seconds"] = round(time.monotonic() - started, 4)
                self._emit(event)
                return result
            except HTTPError as exc:
                detail = redact(exc.read().decode("utf-8", "replace"), key)[:600]
                error = APIError(f"{kind} HTTP {exc.code}: {detail}")
                retry = exc.code in (408, 429, 500, 502, 503, 504)
                event.update(http_status=exc.code, error=str(error))
                retry_after = exc.headers.get("Retry-After", "")
            except QueryTimeout:
                event["error"] = "Query budget interrupted an in-flight API request; billing unknown"
                event["elapsed_seconds"] = round(time.monotonic() - started, 4)
                self._emit(event)
                raise
            except (URLError, socket.timeout, TimeoutError, HTTPException, OSError) as exc:
                error = APIError(f"{kind} transport error: {redact(exc, key)}")
                retry = True
                retry_after = ""
                event["error"] = str(error)
            except (ValueError, APIError) as exc:
                error = APIError(f"{kind} invalid response: {redact(exc, key)}")
                retry_after = ""
                event["error"] = str(error)
            event["elapsed_seconds"] = round(time.monotonic() - started, 4)
            self._emit(event)
            if not retry or attempt == self.cfg["max_retries"]:
                raise error
            delay = min(20, 2 ** attempt)
            if retry_after.isdigit():
                delay = min(60, max(delay, int(retry_after)))
            if delay >= self.remaining():
                raise QueryTimeout("Insufficient remaining budget for API retry")
            time.sleep(delay)

    def embed(self, texts, query=False):
        url = self.cfg["query_embedding_url"] if query else self.cfg["embedding_url"]
        if "/compatible-mode/" not in url:
            # DashScope's native endpoint exposes text_type/instruct; compatible-mode does not.
            parameters = {"dimension": self.cfg["dimensions"], "text_type": "query" if query else "document"}
            if query:
                parameters["instruct"] = self.cfg["query_embedding_instruction"]
            result = self._post("embedding", url, {
                "model": self.cfg["embedding_model"], "input": {"texts": texts},
                "parameters": parameters})
            rows = [{"index": row.get("text_index", row.get("index")), "embedding": row["embedding"]}
                    for row in result["output"]["embeddings"]]
        else:
            result = self._post("embedding", self.cfg["embedding_url"], {
                "model": self.cfg["embedding_model"], "input": texts,
                "dimensions": self.cfg["dimensions"], "encoding_format": "float"})
            rows = result["data"]
        rows = sorted(rows, key=lambda r: r["index"])
        if [r["index"] for r in rows] != list(range(len(texts))):
            raise APIError("Embedding API returned missing or duplicate rows")
        vectors = np.asarray([r["embedding"] for r in rows], dtype=np.float32)
        if vectors.shape != (len(texts), self.cfg["dimensions"]) or not np.isfinite(vectors).all():
            raise APIError("Embedding dimensions or values are invalid")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if (norms == 0).any():
            raise APIError("Embedding API returned zero vectors")
        return vectors / norms

    def rerank(self, question, passages):
        result = self._post("rerank", self.cfg["rerank_url"], {
            "model": self.cfg["rerank_model"],
            "input": {"query": question, "documents": passages},
            "parameters": {"top_n": len(passages), "return_documents": False,
                           "instruct": "Given a web search query, retrieve relevant passages that answer the query."}})
        rows = result["output"]["results"]
        if sorted(r["index"] for r in rows) != list(range(len(passages))):
            raise APIError("Rerank API returned missing or duplicate candidates")
        if any(not math.isfinite(r["relevance_score"]) for r in rows):
            raise APIError("Rerank API returned nonfinite scores")
        return sorted(rows, key=lambda r: (-r["relevance_score"], r["index"]))

    def _chat_payload(self, messages, max_tokens, tools=None, tool_choice=None, json_mode=False):
        payload = {
            "model": self.cfg["chat_model"],
            "messages": messages,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if tools:
            payload["tools"] = tools
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice
        thinking = self.cfg.get("chat_thinking")
        if thinking is None:
            thinking = "disabled" if "api.deepseek.com" in self.cfg["chat_url"] else "dashscope_off"
        if thinking == "dashscope_off":
            payload["enable_thinking"] = False
            payload["temperature"] = self.cfg["temperature"]
        elif thinking == "disabled":
            payload["thinking"] = {"type": "disabled"}
            payload["temperature"] = self.cfg["temperature"]
        elif thinking == "enabled":
            payload["thinking"] = {"type": "enabled"}
        if self.cfg.get("chat_seed") is not None:
            payload["seed"] = self.cfg["chat_seed"]
        return payload

    def chat_messages(self, messages, max_tokens, tools=None, tool_choice=None, json_mode=False):
        payload = self._chat_payload(messages, max_tokens, tools=tools, tool_choice=tool_choice, json_mode=json_mode)
        result = self._post("chat", self.cfg["chat_url"], payload)
        choice = result["choices"][0]
        return {
            "finish_reason": choice.get("finish_reason"),
            "message": choice.get("message") or {},
        }

    def chat(self, system, user, max_tokens):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        response = self.chat_messages(messages, max_tokens, json_mode=True)
        if response.get("finish_reason") == "length":
            raise APIError("Chat response truncated at the output token limit")
        content = response["message"].get("content")
        try:
            parsed = json.loads(content)
        except (ValueError, TypeError) as exc:
            raise APIError("Chat model did not return valid JSON") from exc
        if not isinstance(parsed, dict):
            raise APIError("Chat model must return a JSON object")
        return parsed

    def usage(self):
        groups = {}
        unknown = False
        for event in self.events:
            group = groups.setdefault(event["kind"], {"requests": 0, "successful_requests": 0,
                "known_input_tokens": 0, "known_output_tokens": 0, "usage_complete": True})
            group["requests"] += 1
            usage = event.get("usage")
            if not event["success"] or not isinstance(usage, dict):
                group["usage_complete"] = False
                unknown = True
                continue
            group["successful_requests"] += 1
            if event["kind"] in ("embedding", "rerank"):
                inputs = usage.get("prompt_tokens", usage.get("input_tokens", usage.get("total_tokens")))
                outputs = 0
            else:
                inputs = usage.get("prompt_tokens", usage.get("input_tokens"))
                outputs = usage.get("completion_tokens", usage.get("output_tokens"))
            if type(inputs) is not int or type(outputs) is not int:
                group["usage_complete"] = False
                unknown = True
            else:
                group["known_input_tokens"] += inputs
                group["known_output_tokens"] += outputs
        known_input = sum(g["known_input_tokens"] for g in groups.values())
        known_output = sum(g["known_output_tokens"] for g in groups.values())
        rates = self.cfg["prices_cny_per_million_tokens"]
        prices = {"embedding": (rates["embedding_input"], 0),
                  "rerank": (rates["rerank_input"], 0),
                  "chat": (rates["chat_input"], rates["chat_output"])}
        estimated = 0.0
        for kind, group in groups.items():
            inp, out = prices[kind]
            if inp is None or out is None:
                estimated = None
                break
            estimated += (group["known_input_tokens"] * inp + group["known_output_tokens"] * out) / 1e6
        if unknown:
            estimated = None
        return {"api_requests": len(self.events), "api_usage": groups,
                "model_input_tokens": None if unknown else known_input,
                "model_output_tokens": None if unknown else known_output,
                "estimated_cost_cny": estimated,
                "token_notes": ("Usage incomplete after failed/in-flight requests; known subtotals are in api_usage."
                                if unknown else "Provider usage: embedding/rerank total_tokens counted as input; chat prompt/completion counted separately. Retries included. Cost excludes discounts and is null until prices are configured.")}
