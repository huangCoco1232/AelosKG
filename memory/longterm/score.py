"""Offline diagnostic only. This module is never imported by the memory engine."""

import json, re, sys
from collections import Counter
from pathlib import Path
from datetime import datetime
from .read import temporal_guard
from .accept import dump, save, Memory


def clean(value):
    text = str(value).casefold().strip().rstrip(".")
    for fmt in (
        "%Y-%m-%d",
        "%Y-%m",
        "%d %B %Y",
        "%d %B, %Y",
        "%B %d, %Y",
        "%B %Y",
        "%B, %Y",
        "%d %b %Y",
    ):
        try:
            d = datetime.strptime(text, fmt)
            return d.strftime("%Y-%m-%d" if "%d" in fmt else "%Y-%m")
        except ValueError:
            pass
    return " ".join(re.findall(r"\w+", text))


def score(data, out, prefix=""):
    predictions = list(map(json.loads, (out / (prefix + "predictions.jsonl")).open()))
    samples = json.load(open(data))
    if prefix:
        samples = samples[: len(set(x["sample_id"] for x in predictions))]
    assert len(predictions) == sum(len(x["qa"]) for x in samples)
    m = Memory(out / "memory.sqlite", readonly=True)
    stats = Counter()
    stages = Counter()
    cursor = 0
    with (out / (prefix + "trace.jsonl")).open("w") as log:
        for x in samples:
            s = x["sample_id"]
            conversation = x["conversation"]
            raw = {
                t["dia_id"]: t
                for k, ts in conversation.items()
                if re.fullmatch("session_[0-9]+", k)
                for t in ts
            }
            stored = {t["dia_id"]: t for t in m.rows(s, "turns")}
            ids = {r["dia_id"] for r in m.rows(s, "evidence")}
            for i, qa in enumerate(x["qa"], 1):
                row = predictions[cursor]
                cursor += 1
                assert (row["sample_id"], row["number"], row["question"]) == (
                    s,
                    i,
                    qa["question"],
                )
                if prefix:
                    row.update(temporal_guard(row["question"], row["evidence"], row))
                gold = qa.get("evidence") or []
                expect = qa.get("answer")
                graph = {t["dia_id"] for t in row["evidence"] if t["path"] == "graph"}
                provided = [t["dia_id"] for t in row["evidence"]]
                cites = set(row["citations"])
                assert cites <= set(provided)
                media = bool(
                    re.search(
                        r"\b(image|photo|picture|pictured|shown)\b",
                        qa["question"],
                        re.I,
                    )
                ) or any(raw.get(d, {}).get("img_url") for d in gold)
                known = bool(gold) and all(d in raw for d in gold)
                exact = expect is not None and clean(row["answer"]) == clean(expect)
                stats["questions"] += 1
                stats["no_evidence"] += not provided
                stats["unknown"] += not cites
                stats["unsupported_id"] += bool(
                    row.get("invalid_output", {}).get("citations")
                )
                stats["model_failure"] += bool(row.get("error"))
                stats["keyword_included"] += bool(set(provided) - graph)
                stats["keyword_cited"] += bool(cites - graph)
                stats["media_review"] += media
                stats["missing_or_invalid_gold"] += not known
                stats["date_guard"] += bool(row.get("guard"))
                if known:
                    stats["valid_gold"] += 1
                    stats["graph_hit"] += bool(graph.intersection(gold))
                    stats["any_hit"] += bool(set(provided).intersection(gold))
                    stats["all_hit"] += set(gold) <= set(provided)
                    stats["citation_hit"] += bool(cites.intersection(gold))
                if not known or expect is None:
                    stage = "missing_annotation_review"
                elif media:
                    stage = "media_review"
                elif exact and cites.intersection(gold):
                    stage = "exact_with_reference"
                elif exact:
                    stage = "citation_review"
                elif any(d not in stored for d in gold):
                    stage = "import_failure"
                elif any(stored[d]["state"] == "failed" for d in gold):
                    stage = "extraction_failure"
                elif not provided:
                    stage = "no_evidence"
                elif not set(gold) <= set(provided):
                    stage = (
                        "extraction_gap"
                        if (set(gold) - set(provided)) - ids
                        else "retrieval_miss"
                    )
                elif not cites:
                    stage = "abstention_review"
                elif not cites.intersection(gold):
                    stage = "citation_review"
                else:
                    stage = "generation_review"
                stages[stage] += 1
                row.update(
                    stage=stage,
                    input_ids=provided,
                    gold_evidence=gold,
                    gold_answer=expect,
                    category=qa.get("category"),
                    media_review=media,
                    exact=exact,
                    citation_overlap=sorted(cites.intersection(gold)),
                    missing_gold=not known,
                )
                print(dump(row), file=log)
    m.close()
    report = dict(counts=stats, diagnostic_stages=stages)
    save(out / (prefix + "score.json"), report)
    print(report)


if __name__ == "__main__":
    score(sys.argv[1], Path(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "")
