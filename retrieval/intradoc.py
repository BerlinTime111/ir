"""Bounded, label-free evidence search inside already selected documents.

Search/OCR normalization is used only for scoring. Returned intervals always
address the original document; citations are never taken from normalized text.
"""
from __future__ import annotations

from collections import Counter
import math
import re

STOP = set("a an the and or of to in on at by for from with as is was were are be been being this that these those it its their they who what which when where why how i me my you your we our he she his her have has had do does did can could would should will may might one two than then into about through between before after during same also more most very not only all any some name named full please tell find looking need particular specific following based details title year years published written author person company film movie question".split())


def merge(spans):
    result = []
    for start, end in sorted(spans):
        if end <= start:
            continue
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((start, end))
    return result


def uncovered(span, existing):
    start, end = span
    parts = []
    for left, right in merge(existing):
        if right <= start:
            continue
        if left >= end:
            break
        if left > start:
            parts.append((start, left))
        start = max(start, right)
    if start < end:
        parts.append((start, end))
    return parts


def search_text(text):
    # OCR often puts spaces between every character of an English word.
    return re.sub(r"\b(?:[a-zA-Z]\s+){2,}[a-zA-Z]\b", lambda m: re.sub(r"\s+", "", m[0]), text).casefold()


def tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+", search_text(text)) if len(t) > 1 and t not in STOP]


def loose_phrase(phrase):
    # Match original offsets, including page prefixes and character-spaced OCR.
    words = [r"\s*".join(map(re.escape, word)) for word in phrase.split()]
    return r"(?<![a-zA-Z])" + r"\s+".join(words) + r"(?![a-zA-Z])"


def anchors(text, question, window):
    q = question.casefold()
    phrases = []
    if any(t in q for t in ("chapter", "thesis", "dissertation", "contents")):
        phrases += ["table of contents"]
    if any(t in q for t in ("acknowledg", "thanked", "husband", "wife", "spouse")):
        phrases += ["acknowledgments", "acknowledgements"]
    if any(t in q for t in ("author", "affiliat")):
        phrases += ["authors and affiliations", "author information"]
    if any(t in q for t in ("child", "children", "oldest", "eldest", "born")):
        phrases += ["timeline"]
    rows = []
    for phrase in phrases:
        for i, match in enumerate(re.finditer(loose_phrase(phrase), text, re.I)):
            if i == 2:
                break
            rows.append((max(0, match.start() - 80), min(len(text), match.start() + window - 80), phrase))
    return rows


def locate(text, question, hit, existing, cfg):
    """Add up to a fixed number of new original characters per document."""
    mode = cfg.get("reader_local_mode", "off")
    if mode == "off":
        return existing, {"mode": mode, "added_chars": 0, "selected": []}
    budget = cfg.get("reader_local_extra_chars", 4000)
    window = cfg.get("reader_local_window_chars", 1400)
    base = merge(existing)
    choices = []
    if mode == "adjacent":
        # No question-dependent search; spend the same cap around the matched hit.
        choices = [(hit["start"], min(len(text), hit["end"] + budget), 0.0, "after_hit"),
                   (max(0, hit["start"] - budget), hit["start"], 0.0, "before_hit")]
    elif mode == "search":
        query = Counter(tokens(question))
        focus = Counter(tokens(re.split(r"[.!?]\s+", question)[-1]))
        stride = max(200, window - 300)
        segments = [(s, min(len(text), s + window)) for s in range(0, len(text), stride)]
        counts = [Counter(tokens(text[a:b])) for a, b in segments]
        df = Counter(t for c in counts for t in c)
        avg = sum(sum(c.values()) for c in counts) / max(1, len(counts))
        idf = {t: math.log(1 + (len(counts) - df[t] + .5) / (df[t] + .5)) for t in query}
        def score(start, end, c):
            length = sum(c.values())
            value = sum((1 + (1.5 if t in focus else 0)) * idf[t] * c[t] * 2.2 /
                        (c[t] + 1.2 * (.25 + .75 * length / max(1, avg))) for t in query if c[t])
            # Direct relationship words provide a local target even in long OCR texts.
            local = search_text(text[start:end])
            for group in (("husband", "wife", "spouse"), ("eldest", "oldest", "birth"),
                          ("production controller",), ("conclusions",)):
                if any(word in question.casefold() for word in group) and any(word in local for word in group):
                    value += 4
            return value
        for (start, end), c in zip(segments, counts):
            value = score(start, end, c)
            if value > 0:
                choices.append((start, end, value, "lexical"))
        # One strong structural window is reserved; remaining slots compete lexically.
        navigation = anchors(text, question, window)
        if navigation:
            first = navigation[0]
            choices.append((*first[:2], max((x[2] for x in choices), default=0) + 1, first[2]))
        choices.sort(key=lambda x: (-x[2], x[0]))
    else:
        raise ValueError("Unknown reader_local_mode")
    selected, added = [], []
    for start, end, value, reason in choices:
        if budget <= 0:
            break
        for left, right in uncovered((start, end), [*base, *added]):
            right = min(right, left + budget)
            if right - left < 20:
                continue
            added.append((left, right))
            selected.append({"start": left, "end": right, "score": round(value, 5), "reason": reason})
            budget -= right - left
    return merge([*base, *added]), {"mode": mode, "added_chars": sum(b - a for a, b in added),
                                    "selected": selected}
