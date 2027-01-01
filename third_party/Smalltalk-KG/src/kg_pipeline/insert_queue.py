from __future__ import annotations
from typing import Dict, Any
from datetime import datetime
import os, json

CONTEXT = {
    "@context": {
        "xsd": "http://www.w3.org/2001/XMLSchema#",
        "wd": "http://www.wikidata.org/entity/",
        "ex": "urn:kg:/",

        "Episode": "ex:Episode",
        "topic": "ex:topic",
        "season": "ex:season",
        "qualifiers": "ex:qualifiers",
        "level": "ex:level",
        "trend": "ex:trend",
        "duration": "ex:duration",
        "confidence": "ex:confidence",
        "provenance": "ex:provenance",
        "valid_from": {"@id": "ex:valid_from", "@type": "xsd:dateTime"},
        "valid_to":   {"@id": "ex:valid_to",   "@type": "xsd:dateTime"},

        "place_qid": {"@id": "ex:place", "@type": "@id"},
        "person":    {"@id": "ex:person", "@type": "@id"},
        "graph":     {"@id": "ex:graph",  "@type": "@id"},

        "sameAs": {"@id": "http://www.w3.org/2002/07/owl#sameAs", "@type": "@id"}
    }
}

def write_jsonld(episode: Dict[str,Any], outbox_dir: str) -> str:
    dt = datetime.fromisoformat(episode["valid_from"].replace("Z","+00:00"))
    year, week, _ = dt.isocalendar()
    graph_id = f"urn:kg:G_{year}_W{week:02d}"
    graph_dir = os.path.join(outbox_dir, f"G_{year}_W{week:02d}")
    os.makedirs(graph_dir, exist_ok=True)
    fname = f"{episode['episode_id']}.jsonld"
    path = os.path.join(graph_dir, fname)

    ep_iri = f"urn:kg:episode:{episode['episode_id']}"
    person_iri = f"urn:kg:person:{episode['person_id']}"

    topic_in = dict(episode.get("topic", {}))
    qid = topic_in.get("place_qid")
    if qid and qid != "Q0":
        topic_in["place_qid"] = f"wd:{qid}"
        # Alternative lokal gespiegelt:
        # local_place = f"urn:kg:place:{qid}"
        # topic_in["place_qid"] = local_place
        # topic_in["sameAs"] = f"wd:{qid}"
    else:
        topic_in.pop("place_qid", None)

    obj = {
        **CONTEXT,
        "@id": ep_iri,
        "@type": "Episode",
        "graph": graph_id,
        "person": person_iri,
        "person_id": episode["person_id"],
        "topic": topic_in,
        "qualifiers": episode["qualifiers"],
        "valid_from": episode["valid_from"],
        "valid_to": episode["valid_to"],
        "provenance": episode["provenance"],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    return path