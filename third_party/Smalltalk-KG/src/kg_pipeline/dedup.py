from __future__ import annotations
from typing import List, Dict, Any, Tuple
from datetime import datetime
from collections import defaultdict, Counter
from statistics import median
from .normalization import is_neighbor_season
from .utils.resolver import PlaceResolver

def iso_week_year(dt: datetime) -> Tuple[int,int]:
    iso = dt.isocalendar()
    return iso[0], iso[1]

def place_similarity(a_qid: str, b_qid: str) -> float:
    if not a_qid or not b_qid:
        return 0.0
    return 1.0 if a_qid == b_qid else 0.0

def merge_candidates(cands: List[Dict[str,Any]], resolver: PlaceResolver, time_delta_hours:int=48) -> List[Dict[str,Any]]:
    groups = defaultdict(list)
    for c in cands:
        y,w = iso_week_year(datetime.fromisoformat(c["valid_from"].replace("Z","+00:00")))
        groups[(c["person_id"], y, w)].append(c)

    merged_all: List[Dict[str,Any]] = []
    for (pid,y,w), items in groups.items():
        used = [False]*len(items)
        for i, a in enumerate(items):
            if used[i]:
                continue
            acc = a.copy()
            acc.setdefault("provenance", {})
            acc["provenance"]["turn_ids"] = [a["provenance"]["turn_id"]]
            notes = [a.get("qualifiers", {}).get("notes","")]
            levels = [a["qualifiers"]["level"]]
            trends = [a["qualifiers"].get("trend",0)]
            conf = [a["qualifiers"]["confidence"]]

            for j, b in enumerate(items[i+1:], start=i+1):
                if used[j]:
                    continue
                if can_merge(a, b, resolver, time_delta_hours):
                    used[j] = True
                    levels.append(b["qualifiers"]["level"])
                    trends.append(b["qualifiers"].get("trend",0))
                    conf.append(b["qualifiers"]["confidence"])
                    if b.get("qualifiers", {}).get("notes"):
                        notes.append(b["qualifiers"]["notes"])
                    acc["provenance"]["turn_ids"].append(b["provenance"]["turn_id"])

            # Aggregation nach RE-4: level = Median, trend = Mehrheit, confidence = max
            acc["qualifiers"]["level"] = int(round(median(levels)))
            trend_counts = Counter(trends)
            acc["qualifiers"]["trend"] = trend_counts.most_common(1)[0][0]
            acc["qualifiers"]["confidence"] = max(conf)
            if any(n for n in notes):
                acc["qualifiers"]["notes"] = "; ".join([n for n in notes if n])
            merged_all.append(acc)
    return merged_all

def can_merge(a: Dict[str,Any], b: Dict[str,Any], resolver: PlaceResolver, time_delta_hours:int) -> bool:
    if a["topic"]["name"] != b["topic"]["name"]:
        return False
    sa = a["topic"].get("season")
    sb = b["topic"].get("season")
    if not (sa == sb or is_neighbor_season(sa, sb)):
        return False
    qa = a["topic"].get("place_qid","Q0")
    qb = b["topic"].get("place_qid","Q0")
    if place_similarity(qa, qb) < 0.7:
        return False
    ta = datetime.fromisoformat(a["valid_from"].replace("Z","+00:00"))
    tb = datetime.fromisoformat(b["valid_from"].replace("Z","+00:00"))
    delta = abs((ta - tb).total_seconds())/3600.0
    return delta <= time_delta_hours