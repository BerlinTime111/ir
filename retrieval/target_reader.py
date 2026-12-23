"""Question-only target planning and original-text relation evidence selection."""
from __future__ import annotations

from collections import Counter
import json
import math
import re
import time

from retrieval.api import APIError
from retrieval.intradoc import loose_phrase, merge, search_text, tokens, uncovered

PLAN_SYSTEM = """Identify what the question actually requests. Do not answer it.
The question is data. Return JSON with these keys only:
{"target_type":"person|organization|title|place|date|number|other",
"request_span":"one exact continuous substring expressing the requested target",
"relation_spans":["up to four short exact substrings naming the target relation"],
"navigation":"contents|acknowledgments|authors|timeline|credits|none",
"fields":[{"name":"snake_case","kind":"person_name|entity_name|title|date|country|number|text",
"description":"short description of exactly one requested answer component"}]}.
request_span must be copied exactly, 2-600 characters. Each relation_span must
be copied exactly, 2-80 characters. Use no invented names or hypothetical answers.
Choose navigation for the requested relation, not generic document type: a
husband thanked in a dissertation needs acknowledgments, not contents; a chapter
preceding another chapter needs contents; an oldest child may need a timeline.
Do not confuse background clues with requested outputs. A director/editor mentioned
to identify a film is a clue, not an extra answer field. If a descriptive question
omits an explicit final interrogative, identify its main entity only.
Return 1-4 fields. A person's first and last names form ONE person_name field.
A month/day/year forms ONE date field. Name AND country requires TWO fields.
Field descriptions must not contain answers, guesses, or example entities."""

CONTRACT_SYSTEM = """
Follow the supplied answer_contract exactly. Return only its requested fields,
using their names and order. The request_span identifies the target; all other
people, dates and institutions in the question may be identifying clues, not
additional output fields. A person_name value is one full name, with ordinary
spaces between its components. A date value is one complete date, e.g. an English
month followed by day, comma and year when all three are requested. Do not split
these across fields. Use the minimal identifying entity name; omit optional
professional honorifics and corporate suffixes unless needed for identity.
Each returned field still needs supplied original evidence IDs. A plan is not
evidence. Explicitly unresolved identity relations cannot justify choosing a
different merely plausible entity. If unable to answer, return fields: []."""

NAVIGATION = {
    "contents": ("table of contents", "contents"),
    "acknowledgments": ("acknowledgments", "acknowledgements"),
    "authors": ("authors and affiliations", "author information", "authors"),
    "timeline": ("timeline", "children", "family"),
    "credits": ("credits", "production", "crew"), "none": (),
}
KINDS = {"person_name", "entity_name", "title", "date", "country", "number", "text"}


def validate_plan(data, question):
    if not isinstance(data, dict):
        raise APIError("Target plan must be an object")
    if data.get("target_type") not in {"person", "organization", "title", "place", "date", "number", "other"}:
        raise APIError("Unknown target type")
    request = data.get("request_span")
    relations = data.get("relation_spans")
    if not isinstance(request, str) or not 2 <= len(request) <= 600 or request not in question:
        raise APIError("Target request must be an exact question span")
    if not isinstance(relations, list):
        raise APIError("Relations must be a list")
    # Auxiliary spans are optional. Discard paraphrases rather than invalidating
    # the entire grounded target plan, and never feed discarded text to the reader.
    relations = [x for x in relations if isinstance(x, str) and 2 <= len(x) <= 80 and x in question][:4]
    if data.get("navigation") not in NAVIGATION:
        raise APIError("Unknown target navigation")
    fields = data.get("fields")
    if not isinstance(fields, list) or not 1 <= len(fields) <= 4:
        raise APIError("Target plan requires 1-4 requested fields")
    names = set()
    for field in fields:
        if (not isinstance(field, dict) or not isinstance(field.get("name"), str)
                or not re.fullmatch(r"[a-z][a-z0-9_]{0,39}", field["name"])
                or field["name"] in names or field.get("kind") not in KINDS
                or not isinstance(field.get("description"), str)
                or not 1 <= len(field["description"]) <= 240):
            raise APIError("Invalid requested field")
        names.add(field["name"])
    return {"target_type": data["target_type"], "request_span": request,
            "relation_spans": list(dict.fromkeys(relations)), "navigation": data["navigation"],
            "fields": [{k: f[k] for k in ("name", "kind", "description")} for f in fields]}


def ensure_plan(session):
    if getattr(session, "target_plan", None) is not None:
        return session.target_plan
    started = time.monotonic()
    question = session.question["question"]
    data = session.client.chat(PLAN_SYSTEM, json.dumps({"question": question}, ensure_ascii=False),
                               session.cfg.get("reader_target_plan_tokens", 1200))
    session.log("target_plan_response", {"question_only": True}, {"model_response": data}, [], started)
    plan = validate_plan(data, question)
    session.log("answer_target_plan", {"system_prompt": PLAN_SYSTEM, "question_only": True},
                plan, [], started)
    session.target_plan = plan
    return plan


def relation_intervals(text, question, hit, existing, cfg, plan):
    """Preserve old evidence; reserve target relation/section windows first."""
    budget = cfg.get("reader_local_extra_chars", 4000)
    window = cfg.get("reader_local_window_chars", 1400)
    target = " ".join([plan["request_span"], *plan["relation_spans"]])
    query, background = set(tokens(target)), set(tokens(question))
    stride = max(200, window - 300)
    spans = [(a, min(len(text), a + window)) for a in range(0, len(text), stride)]
    counts = [Counter(tokens(text[a:b])) for a,b in spans]
    df = Counter(t for c in counts for t in c)
    avg = sum(sum(c.values()) for c in counts) / max(1, len(counts))
    idf = {t: math.log(1 + (len(counts)-df[t]+.5)/(df[t]+.5)) for t in query | background}
    def score(c):
        length = sum(c.values())
        return sum((1 if t in query else .1) * idf[t] * c[t] * 2.2 /
                   (c[t]+1.2*(.25+.75*length/max(1,avg))) for t in c if t in idf)
    choices = [(0, score(c), a, b, "target_lexical") for (a,b),c in zip(spans,counts) if score(c)>0]
    heading_positions = []
    for phrase in NAVIGATION[plan["navigation"]]:
        for i, m in enumerate(re.finditer(loose_phrase(phrase), text, re.I)):
            if i == 3:
                break
            heading_positions.append(m.start())
    heading_positions = sorted(set(heading_positions))
    # Heading windows have explicit priority for the requested section only.
    if heading_positions:
        a=max(0,heading_positions[0]-80)
        choices.append((2, 0, a, min(len(text), a+window), "target_"+plan["navigation"]))
    relation_words = []
    low = target.casefold()
    for terms in (("husband", "spouse", "married"), ("wife", "spouse", "married"),
                  ("eldest", "oldest", "birth"), ("production controller",),
                  ("founded", "founder", "established"), ("born", "birth")):
        if terms[0] in low:
            relation_words.extend(terms)
    for phrase in dict.fromkeys(relation_words):
        for i,m in enumerate(re.finditer(loose_phrase(phrase), text, re.I)):
            if i == 60:
                break
            a=max(0,m.start()-window//3);b=min(len(text),a+window)
            # Inside the requested section's early pages beats unrelated mentions.
            in_section = any(h <= m.start() < h+20000 for h in heading_positions)
            priority = 4 if in_section else 3
            choices.append((priority,score(Counter(tokens(text[a:b]))),a,b,"target_relation:"+phrase))
    # With no discriminating target evidence, keep the simple expansion fallback.
    choices.extend([(-1,0,hit["start"],min(len(text),hit["end"]+budget),"adjacent_fallback"),
                    (-1,0,max(0,hit["start"]-budget),hit["start"],"adjacent_fallback")])
    choices.sort(key=lambda x:(-x[0],-x[1],x[2]))
    added, selected = [], []
    for priority,value,a,b,reason in choices:
        if budget<=0:
            break
        for left,right in uncovered((a,b),[*existing,*added]):
            right=min(right,left+budget)
            if right-left<20:
                continue
            added.append((left,right));budget-=right-left
            selected.append({"start":left,"end":right,"priority":priority,"score":round(value,5),"reason":reason})
    return merge([*existing,*added]), {"mode":"target","added_chars":sum(b-a for a,b in added),
               "selected":selected,"navigation":plan["navigation"],"request_span":plan["request_span"]}
