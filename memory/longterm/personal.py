"""Qwen first, with scoped control commands and failure-only recovery."""

import re
from . import model
from .extract import record, checked_model, rules, norm, EVENT, no_statement, base

# Each expression must match the whole clause, never a quote embedded in a question.
PATTERNS = [
    (
        "live in",
        r"我(?:现在|目前|已经|刚)?(?:住在|搬到了|搬去了|搬到)(.+?)了?|I (?:now |currently |just )?(?:live in|moved to) (.+)",
    ),
    ("work at", r"我(?:现在|目前)?在(.+?)(?:上班|工作)|I (?:now )?work at (.+)"),
    ("name", r"我叫(.+)|我的名字是(.+)|my name is (.+)"),
    ("plan", r"我(?:打算|计划)(.+)|I (?:plan to|intend to|am planning to) (.+)"),
    ("plays", r"I play (?:the )?(.+)|我会((?:弹|吹|拉|打).+)"),
    ("hobby", r"我的爱好是(.+)|my (?:main )?hobby is (.+)"),
    (
        "likes",
        r"我(?:一直|最近|现在|特别|非常|很|最|也)?(?:喜欢|爱好)(.+?)了?|I (?:really |also |just |now |always )?(?:like|love|enjoy) (.+)|I(?: am|[’\x27]m) (?:keen on|into|interested in) (.+)",
    ),
    (
        "dislikes",
        r"我(?:现在|已经)?(?:不再喜欢|不喜欢|讨厌)(.+?)了?|I (?:no longer like|don.t like|dislike|hate) (.+)",
    ),
]
UNCERTAIN = re.compile(
    r"可能|假如|也许|如果|听说|好像|\b(?:maybe|if|might|perhaps|would)\b", re.I
)


def clauses(text):
    return [
        s.strip()
        for s in re.split(r"[。！!；;，,]|(?<=[?？])|\.(?=\s|$)", text)
        if s.strip()
    ]


def explicit(t, line):
    if no_statement(line) or UNCERTAIN.search(line):
        return []
    for rel, pattern in PATTERNS:
        m = re.fullmatch(pattern, line, re.I)
        if not m:
            continue
        value = next(x for x in m.groups() if x).strip()
        if len(value) > 80 or re.search(
            r"^(?:你|他|她|它|this|that|it|you|to|him|her)$|但是|不过|不再|\b(?:but|instead|used to)\b",
            value,
            re.I,
        ):
            return []
        r = record(
            t,
            "fact",
            t["speaker_id"],
            "likes" if rel == "dislikes" else rel,
            value,
            line,
        )
        r["negative"] = rel == "dislikes"
        return [r]
    m = re.fullmatch(
        r"(?:(?:昨天|今天|前天|去年|上个月|上周)?我(?:昨天|今天|前天|去年|上个月|上周)?(去了|参加了|画了|买了|到访了|喝了|看了)(.+)|I (?:just |recently |also )?("
        + EVENT
        + r") (.+))",
        line,
        re.I,
    )
    if m:
        rel, obj = m.groups()[:2] if m[1] else m.groups()[2:]
        return [record(t, "episode", t["speaker_id"], rel.lower(), obj, line)]
    return []


CONTROL = {"pause", "release", "release_id", "delete", "clarify", "recall", "recommend"}


def merge(records):
    unique = {}

    def score(r):
        return sum(
            bool(r.get(k)) for k in ("time_text", "location", "participants")
        ), len(r.get("participants", []))

    for r in records:
        key = tuple(norm(r[k]) for k in ("subject", "relation", "value")) + (
            r["kind"],
            r["negative"],
        )
        if r["kind"] == "episode":
            key += (norm(r.get("time_text", "")), norm(r.get("location", "")))
        if key not in unique or score(r) > score(unique[key]):
            unique[key] = r
    return list(unique.values())


def extract(t, history, *, audit=None):
    text = t["text"]
    if not text.strip():
        return []
    _, event = base().parse(text)
    if event[0] in CONTROL or no_statement(text):
        if audit is not None:
            audit["skipped"] = event[0] if event[0] in CONTROL else "no_statement"
        return []
    if audit is not None:
        audit["called"] = True
    try:
        proposed = model.extract(t, history)
    except Exception as exc:
        if audit is not None:
            audit["fallback"] = f"{type(exc).__name__}: {exc}"
        direct = [r for line in clauses(text) for r in explicit(t, line)]
        rescued = (
            (rules(t, history) or direct)
            if event[0] == "update"
            else (direct or rules(t, history))
        )
        return merge(checked_model(rescued, t, history))
    rejected = []
    if audit is not None:
        audit["raw"] = [dict(x) for x in proposed]
        audit["rejected"] = rejected
    accepted = checked_model(proposed, t, history, rejected=rejected)
    if audit is not None:
        audit["passed"] = len(accepted)
    if event[0] == "update":
        controlled = checked_model(rules(t, history), t, history)
        for r in accepted:
            if r["relation"] == "likes" and r["subject"] == t["speaker_id"]:
                key = base().ALIASES.get(norm(r["value"]), norm(r["value"]))
                for c in controlled:
                    if c["value"] == key:
                        r["value"], r["negative"] = key, c["negative"]
        accepted += controlled
    return merge(accepted)
