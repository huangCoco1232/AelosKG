
from __future__ import annotations
from typing import Dict, Tuple, Optional
from datetime import datetime
import re
from .models import EpisodeCandidate, Topic, Qualifiers, Provenance, Turn
from .utils.resolver import PlaceResolver
from .utils.topics import TopicMapper

SEASON_SYNONYMS = {
    "fall": "autumn",
    "autumn": "autumn",
    "summer": "summer",
    "spring": "spring",
    "winter": "winter"
}

SEASON_ORDER = ["spring","summer","autumn","winter"]

def normalize_season(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    r = raw.strip().lower()
    return SEASON_SYNONYMS.get(r, r if r in SEASON_ORDER else None)

def normalize_topic_name(raw: str, mapper: TopicMapper) -> str:
    return mapper.map_topic(raw)

def normalize_place(text: str, resolver: PlaceResolver) -> str:
    qid = resolver.resolve(text)
    return qid or "Q0"

def is_neighbor_season(a: Optional[str], b: Optional[str]) -> bool:
    if a is None or b is None:
        return False
    if a == b:
        return True
    try:
        ia = SEASON_ORDER.index(a)
        ib = SEASON_ORDER.index(b)
    except ValueError:
        return False
    # circular neighbors
    return (abs(ia - ib) == 1) or (set([a,b]) == set(["spring","winter"]))

def map_trend(value) -> int:
    if value is None:
        return 0
    if isinstance(value, int):
        return -1 if value < 0 else (1 if value > 0 else 0)
    s = str(value).strip().lower()
    mapping = {"down": -1, "decrease": -1, "less": -1, "up": 1, "increase": 1, "more": 1, "steady": 0, "same": 0, "flat": 0}
    return mapping.get(s, 0)

