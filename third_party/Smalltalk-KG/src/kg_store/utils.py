from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional
import re
from functools import lru_cache

from rdflib import URIRef


# ---------- constants / compiled regex ----------
_URN_G_PREFIX = "urn:kg:G_"
_URN_EP_PREFIX = "urn:kg:episode:"
_URN_PERSON_PREFIX = "urn:kg:person:"
_URN_TOPIC_PREFIX = "urn:kg:topic:"

_slug_re = re.compile(r"[^a-z0-9]+")


# ---------- helpers ----------
def _parse_iso_utc(ts_iso: str) -> datetime:
    """
    Fast, robust ISO parsing for timestamps that may end with 'Z'.
    Returns timezone-aware UTC datetime.
    """
    # keep semantics: 'Z' == '+00:00'
    dt = datetime.fromisoformat(ts_iso.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def graph_for(ts_iso: str) -> URIRef:
    dt = _parse_iso_utc(ts_iso)
    y, w, _ = dt.isocalendar()
    return URIRef(f"{_URN_G_PREFIX}{y}_W{w:02d}")


def to_xsd_datetime(ts_iso: str) -> str:
    # keep existing semantics 1:1
    if ts_iso.endswith("Z"):
        return ts_iso
    if ts_iso.endswith("+00:00"):
        return ts_iso[:-6] + "Z"
    return ts_iso + "Z"


def slug(s: str) -> str:
    # same output semantics as before
    s2 = s.strip().lower()
    return _slug_re.sub("-", s2).strip("-")


def episode_iri(episode_id: str) -> URIRef:
    return URIRef(f"{_URN_EP_PREFIX}{episode_id}")


@lru_cache(maxsize=100_000)
def person_iri(person_id: str) -> URIRef:
    """
    Normalisiert Personen-IDs auf eine IRI.

    - Wenn bereits eine absolute IRI (http/https/urn), nutze sie 1:1.
    - Sonst wird 'urn:kg:person:' davor gehängt (für IDs wie 'p-001').

    PERF: cached because person_id repeats heavily in simulations/stress tests.
    """
    if person_id.startswith(("http://", "https://", "urn:")):
        return URIRef(person_id)
    return URIRef(f"{_URN_PERSON_PREFIX}{person_id}")


@lru_cache(maxsize=100_000)
def topic_iri(topic_name: Optional[str]) -> Optional[URIRef]:
    """
    PERF: cached because topic_name repeats heavily (weather/activity/...).
    """
    if not topic_name:
        return None
    return URIRef(f"{_URN_TOPIC_PREFIX}{slug(topic_name)}")
