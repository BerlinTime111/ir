from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_settings(path=None):
    source = Path(path) if path else ROOT / "configs/retrieval.json"
    cfg = json.loads(source.read_text(encoding="utf-8"))
    positive = ["dimensions", "chunk_chars", "embedding_batch_size", "embedding_workers",
                "embedding_tokens_per_minute",
                "request_timeout", "bm25_top_k", "dense_top_k", "rrf_k",
                "rerank_candidates", "max_chunks_per_document", "feedback_documents",
                "feedback_chars_per_document", "expansion_queries", "answer_documents",
                "answer_chars_per_document", "query_max_tokens", "answer_max_tokens"]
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
    if cfg.get("candidate_strategy", "rrf") not in ("rrf", "balanced", "anchored_branch"):
        raise ValueError("Unknown candidate_strategy")
    if cfg.get("final_candidate_strategy", cfg.get("candidate_strategy", "rrf")) not in ("rrf", "balanced", "anchored_branch", "document_consensus"):
        raise ValueError("Unknown final_candidate_strategy")
    if cfg.get("reader_selection", "rerank") not in ("rerank", "document_consensus"):
        raise ValueError("Unknown reader_selection")
    if ("reader_rerank_seed" in cfg or cfg.get("reader_selection") == "document_consensus") and (type(cfg.get("reader_rerank_seed", 10)) is not int or not 1 <= cfg.get("reader_rerank_seed", 10) <= cfg.get("reader_documents", 20)):
        raise ValueError("reader_rerank_seed must fit reader_documents")
    if cfg.get("context_strategy", "leaf") not in ("leaf", "fixed", "auto", "dual"):
        raise ValueError("Unknown context_strategy")
    if cfg.get("context_strategy", "leaf") != "leaf":
        if not cfg.get("hierarchy_dir"):
            raise ValueError("Parent expansion requires hierarchy_dir")
        if cfg.get("context_strategy") != "dual" and cfg.get("candidate_strategy", "rrf") != "rrf":
            raise ValueError("Current hierarchy experiments require RRF candidate selection")
        if cfg["answer_chars_per_document"] < cfg.get("hierarchy_max_chars", 7200):
            raise ValueError("Answer context cap must retain the full expanded parent")
    for field in ("hierarchy_l2_children", "hierarchy_hit_top_k", "hierarchy_min_hits", "hierarchy_max_chars"):
        if field in cfg and (type(cfg[field]) is not int or cfg[field] <= 0):
            raise ValueError(f"{field} must be a positive integer")
    for field in ("hierarchy_branch_top_k", "hierarchy_parent_candidates", "hierarchy_section_max_chars", "branch_seed_candidates"):
        if field in cfg and (type(cfg[field]) is not int or cfg[field] <= 0):
            raise ValueError(f"{field} must be a positive integer")
    if cfg.get("hierarchy_layout", "groups") not in ("groups", "sections"):
        raise ValueError("Unknown hierarchy_layout")
    if cfg.get("hierarchy_support_strategy", "global") not in ("global", "branch"):
        raise ValueError("Unknown hierarchy_support_strategy")
    if cfg.get("context_strategy") == "dual" and cfg["rerank_candidates"] + cfg.get("hierarchy_parent_candidates", 100) > 500:
        raise ValueError("Leaf and parent rerank candidates together must not exceed 500")
    for field in ("hierarchy_coverage_threshold", "hierarchy_root_threshold"):
        if field in cfg and (type(cfg[field]) not in (int, float) or not 0 < cfg[field] <= 1):
            raise ValueError(f"{field} must be a fraction in (0,1]")
    if cfg.get("answer_style", "original") not in ("original", "compact"):
        raise ValueError("answer_style must be original or compact")
    if type(cfg.get("answer_select_documents", False)) is not bool:
        raise ValueError("answer_select_documents must be boolean")
    if cfg["answer_documents"] > 10 and not cfg.get("answer_select_documents", False):
        raise ValueError("Reading more than 10 documents requires citation-based final document selection")
    if cfg["max_retries"] < 0:
        raise ValueError("max_retries must be nonnegative")
    clue_limits = {"clue_max_conditions": 6, "clue_followup_queries": 4,
                   "clue_verify_documents": 40, "clue_global_documents": 40,
                   "clue_source_chars": 7200, "clue_header_chars": 4000,
                   "clue_unit_chars": 1200, "clue_max_entities": 6,
                   "clue_plan_tokens": 6000, "clue_verify_tokens": 10000}
    for field, maximum in clue_limits.items():
        if field in cfg and (type(cfg[field]) is not int or not 1 <= cfg[field] <= maximum):
            raise ValueError(f"{field} must be an integer between 1 and {maximum}")
    if cfg.get("clue_unit_chars", 600) < 20:
        raise ValueError("clue_unit_chars must allow 20-character evidence")
    if cfg.get("clue_global_documents", 16) > cfg.get("clue_verify_documents", 24):
        raise ValueError("Global reader slots must not exceed total reader slots")
    if type(cfg.get("clue_complete_fields_at_generation", False)) is not bool:
        raise ValueError("clue_complete_fields_at_generation must be boolean")
    for field in ("branch_rerank_enabled", "structured_reader_enabled"):
        if type(cfg.get(field, False)) is not bool:
            raise ValueError(f"{field} must be boolean")
    for field, maximum in {"branch_global_seed": 10, "reader_documents": 40,
                           "reader_header_chars": 4000, "reader_context_chars": 7200,
                           "reader_navigation_chars": 6000, "reader_unit_chars": 1200}.items():
        if field in cfg and (type(cfg[field]) is not int or not 1 <= cfg[field] <= maximum):
            raise ValueError(f"{field} must be an integer between 1 and {maximum}")
    if cfg.get("reader_unit_chars", 1000) < 20:
        raise ValueError("Reader units must permit 20-character quotes")
    if cfg.get("reader_local_mode", "off") not in ("off", "adjacent", "search", "target"):
        raise ValueError("Unknown reader_local_mode")
    if cfg.get("reader_output_protocol", "original") not in ("original", "compact"):
        raise ValueError("Unknown reader_output_protocol")
    if cfg.get("reader_answer_format", "original") not in ("original", "canonical"):
        raise ValueError("Unknown reader_answer_format")
    if cfg.get("reader_output_protocol") == "compact" and cfg.get("reader_target_schema_enabled", False):
        raise ValueError("Compact protocol and target-plan contract must be tested separately")
    if type(cfg.get("reader_target_schema_enabled", False)) is not bool:
        raise ValueError("reader_target_schema_enabled must be boolean")
    if "reader_target_plan_tokens" in cfg and (type(cfg["reader_target_plan_tokens"]) is not int or not 200 <= cfg["reader_target_plan_tokens"] <= 2400):
        raise ValueError("reader_target_plan_tokens must be between 200 and 2400")
    for field in ("reader_local_extra_chars", "reader_local_window_chars"):
        if field in cfg and (type(cfg[field]) is not int or not 200 <= cfg[field] <= 6000):
            raise ValueError(f"{field} must be between 200 and 6000")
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
