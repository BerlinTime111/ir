from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_settings(path=None):
    source = Path(path) if path else ROOT / "configs/baseline1_deepseek_flash.json"
    cfg = json.loads(source.read_text(encoding="utf-8"))
    positive = [
        "dimensions", "chunk_chars", "embedding_batch_size", "embedding_workers",
        "embedding_tokens_per_minute", "request_timeout", "bm25_top_k", "dense_top_k",
        "rrf_k", "rerank_candidates", "max_chunks_per_document",
        "answer_documents", "answer_chars_per_document", "answer_max_tokens",
    ]
    for field in positive:
        if type(cfg[field]) is not int or cfg[field] <= 0:
            raise ValueError(f"{field} must be a positive integer")
    if not 0 <= cfg["overlap_chars"] < cfg["chunk_chars"] // 2:
        raise ValueError("overlap_chars must be less than half of chunk_chars")
    batch_limit = 20 if cfg["embedding_model"].startswith("qwen3.7-") else 10
    if cfg["embedding_batch_size"] > batch_limit:
        raise ValueError(f"Configured embedding model accepts at most {batch_limit} inputs per request")
    if cfg["rerank_candidates"] > 500:
        raise ValueError("qwen3-rerank accepts at most 500 documents")
    if cfg.get("answer_style", "compact") not in ("original", "compact"):
        raise ValueError("answer_style must be original or compact")
    if cfg["max_retries"] < 0:
        raise ValueError("max_retries must be nonnegative")
    if cfg.get("chat_thinking") not in (None, "disabled", "enabled", "dashscope_off"):
        raise ValueError("Unknown chat_thinking mode")
    if cfg.get("chat_seed") is not None and type(cfg["chat_seed"]) is not int:
        raise ValueError("chat_seed must be an integer or null")
    if "agent_max_tool_calls" in cfg and (type(cfg["agent_max_tool_calls"]) is not int or not 1 <= cfg["agent_max_tool_calls"] <= 32):
        raise ValueError("agent_max_tool_calls must be an integer between 1 and 32")
    if "agent_search_top_k" in cfg and (type(cfg["agent_search_top_k"]) is not int or not 1 <= cfg["agent_search_top_k"] <= 20):
        raise ValueError("agent_search_top_k must be an integer between 1 and 20")
    if "agent_search_rerank_candidates" in cfg and (type(cfg["agent_search_rerank_candidates"]) is not int or not 1 <= cfg["agent_search_rerank_candidates"] <= 100):
        raise ValueError("agent_search_rerank_candidates must be an integer between 1 and 100")
    if "agent_search_rerank" in cfg and type(cfg["agent_search_rerank"]) is not bool:
        raise ValueError("agent_search_rerank must be boolean")
    if "agent_read_max_chars" in cfg and (type(cfg["agent_read_max_chars"]) is not int or not 200 <= cfg["agent_read_max_chars"] <= 8000):
        raise ValueError("agent_read_max_chars must be an integer between 200 and 8000")
    if "agent_snippet_chars" in cfg and (type(cfg["agent_snippet_chars"]) is not int or not 100 <= cfg["agent_snippet_chars"] <= 1500):
        raise ValueError("agent_snippet_chars must be an integer between 100 and 1500")
    for field in ("embedding_url", "query_embedding_url", "rerank_url", "chat_url"):
        if not cfg[field].startswith("https://"):
            raise ValueError(f"{field} must use HTTPS")
    return cfg


def local_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def public_settings(cfg):
    return {k: v for k, v in cfg.items() if k not in ("api_key_file", "chat_api_key_file")}


def fingerprint(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(raw).hexdigest()
