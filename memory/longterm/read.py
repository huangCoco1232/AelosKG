import json
import re, math
from collections import Counter
import networkx as nx
from .extract import base, norm
from . import model

STOP = set(
    "is were a an what when why how which who whom did does do and to the was that of s she he their her him his at for or on in are have has would had about from with they been by it them could likely go as up some any take i went be this where after before first last time".split()
)


def tokens(text):
    return {
        re.sub(r"(ing|ed|s)$", "", x) if len(x) > 4 else x
        for x in re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text.lower())
        if x not in STOP and (not x.isascii() or len(x) > 1)
    }


def index(m, s, g):
    if "sources" in g.graph:
        return
    turns = {
        t["dia_id"]: dict(
            dia_id=t["dia_id"],
            speaker=g.nodes[t["speaker_id"]]["name"],
            text=t["text"],
            recorded_at=t["recorded_at"],
            session_id=t["session_id"],
        )
        for t in m.rows(s, "turns")
    }
    tf = {k: tokens(t["text"]) for k, t in turns.items()}
    freq = Counter(w for words in tf.values() for w in words)
    src = {}
    for e in m.rows(s, "evidence"):
        src.setdefault(e["memory_id"], []).append(e["dia_id"])
    g.graph.update(sources=src, turns=turns, tf=tf, freq=freq)


def retrieve(m, s, question, limit=6, fallback=True):
    g = m.graph(s)
    index(m, s, g)
    turns = g.graph["turns"]
    src = g.graph["sources"]
    q = norm(question)
    people = [
        n
        for n, d in g.nodes(data=True)
        if d.get("type") == "person"
        and any(
            re.search(r"(?<![a-z])" + re.escape(name) + r"(?![a-z])", q)
            for name in [norm(d["name"]), *json.loads(d["aliases"])]
        )
    ]
    pref = bool(re.search(r"喜欢|\blikes?\b|\benjoys?\b", q))
    objects = {
        v
        for k, v in base().ALIASES.items()
        if (k in q if not k.isascii() else re.search(r"\b" + re.escape(k) + r"\b", q))
    }
    if pref and not people and not re.search(r"谁|\bwho\b", q):
        return dict(scope_id=s, graph_hits=[], evidence=[])
    historical = bool(
        re.search(r"以前|曾经|过去|previously|used to|before|formerly", q)
    )
    asof = re.search(r"\b\d{4}-\d\d-\d\d\b", q)
    roots = people or [
        n
        for n, d in g.nodes(data=True)
        if d.get("type") and (norm(d["name"]) in q or norm(d["name"]) in objects)
    ]
    terms = tokens(q) - {norm(g.nodes[x]["name"]) for x in people}
    freq = g.graph["freq"]

    def relevance(words):
        return sum(
            math.log(1 + len(turns) / (1 + freq[w])) for w in sorted(words & terms)
        )

    paths = {}
    for root in roots:
        for node, dist in nx.single_source_shortest_path_length(
            g, root, cutoff=2
        ).items():
            if node in src:
                paths[node] = min(paths.get(node, 3), dist)
            elif dist == 2 and g.nodes[node].get("type") == "person":
                for mid in g[node]:
                    if mid in src:
                        paths.setdefault(mid, 2)
    if not roots:
        paths = {mid: 0 for mid in src}
    hits = []
    want_when = bool(re.search("when|什么时候|何时|哪天", q))
    for mid, depth in paths.items():
        d = g.nodes[mid]
        if d["kind"] == "fact":
            if d["status"] == "pending":
                continue
            if asof:
                if d["valid_from"][:10] > asof[0] or (
                    d["valid_to"] and d["valid_to"][:10] <= asof[0]
                ):
                    continue
            elif not historical and d["status"] != "current":
                continue
            if pref and (
                d["relation"] != "likes"
                or (objects and d["object"].split(":", 1)[1] not in objects)
            ):
                continue
            if (
                people
                and d["subject_id"] not in people
                and not (d["object"] in people and not pref)
            ):
                continue
            if not people and pref and not d["polarity"]:
                continue
            extra = dict(
                subject=g.nodes[d["subject_id"]]["name"],
                value=g.nodes[d["object"]]["name"],
            )
        else:
            if pref:
                continue
            if asof and not d["event_time"].startswith(asof[0]):
                continue
            extra = dict(
                participants=[
                    g.nodes[n]["name"] for n in g[mid] if g.nodes[n]["type"] == "person"
                ]
            )
        for dia in src[mid]:
            ev = turns[dia]
            if asof and d["kind"] == "fact" and ev["recorded_at"][:10] > asof[0]:
                continue
            score = relevance(g.graph["tf"][dia])
            if not score and not (pref and objects):
                continue
            if historical and d.get("status") == "historical":
                score += 12
            if want_when and d.get("event_time"):
                score += 2
            if depth == 2:
                score *= 0.6
            hits.append((score, dia, dict(id=mid, depth=depth, **d, **extra)))
    hits.sort(key=lambda x: -x[0])
    selected = {}
    for score, dia, mem in hits:
        if dia not in selected and len(selected) >= limit:
            continue
        row = selected.setdefault(dia, dict(**turns[dia], memories=[], path="graph"))
        row["memories"].append(mem)
    if fallback and not pref and not historical and not asof and len(selected) < limit:
        raw = []
        for dia, t in turns.items():
            if people and "person:" + norm(t["speaker"]) not in people:
                continue
            score = relevance(g.graph["tf"][dia])
            if score > 0 and dia not in selected:
                raw.append((score, dia))
        for score, dia in sorted(raw, key=lambda x: -x[0])[: limit - len(selected)]:
            selected[dia] = dict(**turns[dia], memories=[], path="keyword")
    return dict(
        scope_id=s,
        graph_hits=list(dict.fromkeys(x[2]["id"] for x in hits)),
        evidence=list(selected.values()),
    )


def answer(question, evidence_bundle, backend="extractive"):
    evidence = evidence_bundle["evidence"]
    zh = bool(re.search("[一-鿿]", question))
    unknown = dict(answer="无法确定" if zh else "Unknown", citations=[])
    if not evidence:
        return unknown
    allowed = {t["dia_id"] for t in evidence}
    if backend == "qwen":
        result = model.generate(
            question,
            [
                {k: v for k, v in t.items() if k not in ("path", "memories")}
                for t in evidence
            ],
        )
        if not result["citations"] or not set(result["citations"]) <= allowed:
            return dict(**unknown, invalid_output=result)
        return temporal_guard(question, evidence, result)
    q = norm(question)
    t = evidence[0]

    def reply(text):
        return dict(answer=text, citations=[t["dia_id"]])

    if t["memories"]:
        mem = t["memories"][0]
        if mem.get("relation") == "likes" and re.search("喜欢|like|enjoy", q):
            if re.search("谁|who", q):
                return reply(mem["subject"])
            if re.search("什么|what", q):
                return reply(mem["value"])
            return reply(
                ("喜欢" if mem["polarity"] else "不喜欢")
                if zh
                else ("Yes" if mem["polarity"] else "No")
            )
        if re.search("什么时候|何时|哪天|when", q) and mem.get("event_time"):
            return reply(mem["event_time"])
        if "和谁" in q and mem.get("participants"):
            others = [x for x in mem["participants"] if norm(x) not in q]
            if others:
                return reply("、".join(others))
    if re.search(r"\b(both|two|across|each)\b", q):
        pick = {}
        for ev in evidence:
            pick.setdefault(ev["session_id"], ev)
        if len(pick) >= 2:
            pair = list(pick.values())[:2]
            return dict(
                answer=" ".join(x["text"] for x in pair),
                citations=[x["dia_id"] for x in pair],
            )
    if (
        len(tokens(q) - STOP) > 2
        and len(tokens(t["text"]) & tokens(q) - tokens(t["speaker"])) < 2
    ):
        return unknown
    if zh or re.search(r"\b(would|could|likely|might)\b", q):
        return unknown
    phrases = re.split(r"(?<=[.!?])\s+", t["text"])
    best = max(
        phrases, key=lambda x: len(tokens(x) & (tokens(q) - tokens(t["speaker"])))
    )
    if not (tokens(best) & (tokens(q) - tokens(t["speaker"]))):
        return unknown
    return reply(best)


def temporal_guard(question, evidence, result):
    """Only override a single, cited, temporally unambiguous event. Preserve model output."""
    if (
        not re.search(r"^when (did|was)|什么时候|何时", question, re.I)
        or len(result.get("citations", [])) != 1
    ):
        return result
    if re.search("before|after|how long|多久", question, re.I):
        return result
    cited = next((x for x in evidence if x["dia_id"] == result["citations"][0]), None)
    if not cited or cited != evidence[0]:
        return result
    dates = {
        x["event_time"]
        for x in cited["memories"]
        if x.get("event_time") and x.get("time_text")
    }
    if len(dates) != 1:
        return result
    date = dates.pop()
    if date == result["answer"]:
        return result
    return dict(
        answer=date,
        citations=result["citations"],
        model_answer=result["answer"],
        guard="event_time",
    )
