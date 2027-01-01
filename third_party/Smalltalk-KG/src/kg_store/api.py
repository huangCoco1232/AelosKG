# src/kg_store/api.py
from __future__ import annotations
import argparse
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, Response, Query
from fastapi.responses import PlainTextResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from rdflib import Dataset
from rdflib.term import Identifier

app = FastAPI(title="KG Store API", version="0.1.0")

# ---- Runtime state ----
DB_PATH: Optional[str] = None
AUTO_RELOAD: bool = False
DS: Optional[Dataset] = None
CG: Optional[Dataset] = None


def _load_dataset(path: str) -> Dataset:
    """N-Quads Datei laden; default_union=True => alle Named Graphs im Default-Graph sichtbar."""
    ds = Dataset(default_union=True)
    p = Path(path)
    if not p.exists():
        print(f"[api] DB not found at {p}, starting empty dataset.")
        return ds
    ds.parse(str(p), format="nquads")
    print(f"[api] Loaded dataset {p} (triples={len(ds)})")
    return ds


def _ensure_ds() -> Dataset:
    """
    Liefert das aktive Dataset.
    - Bevorzugt CG, falls von Tests/außen injiziert (Back-Compat).
    - Fällt sonst auf DS zurück.
    - Beachtet --auto-reload.
    """
    global DS, CG, DB_PATH, AUTO_RELOAD
    ds = CG if CG is not None else DS
    if ds is None:
        raise HTTPException(status_code=503, detail="Dataset not loaded.")
    if AUTO_RELOAD and DB_PATH:
        ds = _load_dataset(DB_PATH)
        DS = ds
        if CG is not None:
            CG = ds  # falls Tests das Alias nutzen
    return ds


# (Derzeit ungenutzt – praktisches Hilfsformat, falls wir manuell serialisieren wollen)
def _node_to_json(v: Identifier) -> Dict[str, Any]:
    if v is None:
        return {}
    t = v.toPython()
    if hasattr(v, "datatype") and v.datatype:
        return {"type": "literal", "value": str(t), "datatype": str(v.datatype)}
    if hasattr(v, "language") and v.language:
        return {"type": "literal", "value": str(t), "xml:lang": v.language}
    typ = "uri" if v.__class__.__name__ == "URIRef" else "bnode"
    return {"type": typ, "value": str(v)}


@app.get("/__health")
def health():
    triples = len(DS) if DS is not None else 0
    return {"ok": True, "triples": triples, "db": DB_PATH, "auto_reload": AUTO_RELOAD}


@app.get("/meta")
def meta():
    ds = _ensure_ds()
    graphs = [{"graph": str(g.identifier), "triples": len(g)} for g in ds.graphs()]
    graphs.sort(key=lambda x: x["triples"], reverse=True)
    return {"graphs": graphs, "triples": len(ds)}


@app.get("/", response_class=PlainTextResponse)
def root():
    return (
        "KG Store API\n"
        "POST /sparql {\"query\":\"SELECT ...\"}\n"
        "GET  /__health\n"
        "GET  /meta\n"
        "GET  /api/recent_topics?person_id=...&k=...[&compact=true|false]\n"
        "GET  /api/memory_anchor?person_id=...&place_qid=...[&season=...]\n"
        "GET  /api/activity_ideas?person_id=...&season_now=...[&k=...]\n"
        "GET  /api/smalltalk/card?person_id=...&k=...[&place_qid=...][&season=...]\n"
    )


@app.post("/sparql")
def sparql(body: Dict[str, Any]):
    if "query" not in body or not isinstance(body["query"], str):
        raise HTTPException(status_code=400, detail="Body must be JSON with field 'query' (string).")
    ds = _ensure_ds()
    try:
        res = ds.query(body["query"])
        rtype = getattr(res, "type", "").upper()
        if rtype in ("SELECT", "ASK"):
            payload = res.serialize(format="json")
            return Response(content=payload, media_type="application/sparql-results+json")
        elif rtype in ("CONSTRUCT", "DESCRIBE"):
            payload = res.serialize(format="turtle")
            return PlainTextResponse(payload)
        else:
            payload = res.serialize(format="json")
            return Response(content=payload, media_type="application/sparql-results+json")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"SPARQL error: {e}")


# ----------------------- Convenience-APIs -----------------------

@app.get("/api/recent_topics")
def api_recent_topics(
    person_id: str = Query(..., description="z.B. p-001"),
    k: int = Query(5, ge=1, le=50),
    compact: bool = Query(True, description="nur Topic-IRIs oder Objekte mit count")
):
    ds = _ensure_ds()
    q = f"""
    PREFIX ex: <https://example.org/kg#>
    SELECT ?topic (COUNT(?e) AS ?n)
    WHERE {{
      GRAPH <urn:kg:view:recent_only:{person_id}> {{
        ?e a ex:Episode ; ex:aboutTopic ?topic .
      }}
    }}
    GROUP BY ?topic
    ORDER BY DESC(?n)
    LIMIT {k}
    """
    rows = list(ds.query(q))
    items = [{"topic": str(t), "count": int(n)} for (t, n) in rows]
    return {"topics": [i["topic"] for i in items]} if compact else {"topics": items}


@app.get("/api/memory_anchor")
def api_memory_anchor(person_id: str, place_qid: str, season: Optional[str] = None):
    ds = _ensure_ds()
    place_iri = f"http://www.wikidata.org/entity/{place_qid}"
    if season:
        q = f"""
        PREFIX ex: <https://example.org/kg#>
        SELECT ?e ?vf
        WHERE {{
          ?p a ex:Person ; ex:hasEpisode ?e .
          FILTER (?p = <urn:kg:person:{person_id}>)
          ?e ex:place <{place_iri}> ;
             ex:validFrom ?vf ;
             ex:season "{season}" .
        }}
        ORDER BY DESC(?vf)
        LIMIT 1
        """
    else:
        q = f"""
        PREFIX ex: <https://example.org/kg#>
        SELECT ?e ?vf
        WHERE {{
          ?p a ex:Person ; ex:hasEpisode ?e .
          FILTER (?p = <urn:kg:person:{person_id}>)
          ?e ex:place <{place_iri}> ;
             ex:validFrom ?vf .
        }}
        ORDER BY DESC(?vf)
        LIMIT 1
        """
    res = list(ds.query(q))
    if not res:
        return {"anchor": None}
    e, vf = res[0]
    return {"anchor": {"episode": str(e), "valid_from": str(vf)}}


@app.get("/api/activity_ideas")
def api_activity_ideas(person_id: str, season_now: Optional[str] = None, k: int = Query(5, ge=1, le=50)):
    ds = _ensure_ds()
    where_season = f'FILTER(?sea = "{season_now}")' if season_now else ""
    q = f"""
    PREFIX ex: <https://example.org/kg#>
    PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
    SELECT ?topic (MAX(?score) AS ?bestScore)
    WHERE {{
      BIND (<urn:kg:topic:activity> AS ?topic)
      ?p a ex:Person ; ex:hasEpisode ?e .
      FILTER (?p = <urn:kg:person:{person_id}>)
      ?e ex:aboutTopic ?topic .
      OPTIONAL {{ ?e ex:season ?sea . }}
      {where_season}
      OPTIONAL {{ ?e ex:level ?level . }}
      OPTIONAL {{ ?e ex:confidence ?conf . }}
      BIND (IF(BOUND(?level), xsd:decimal(?level), 0.0) AS ?lvl)
      BIND (IF(BOUND(?conf),  xsd:decimal(?conf),  0.0) AS ?cnf)
      BIND (?lvl + 0.2 * ?cnf AS ?score)
    }}
    GROUP BY ?topic
    ORDER BY DESC(?bestScore)
    LIMIT {k}
    """
    res = list(ds.query(q))
    return {"ideas": [{"topic": str(r[0]), "score": str(r[1])} for r in res]}


@app.get("/api/person/profile")
def api_person_profile(
    person_id: str = Query(..., description="z.B. p-001"),
):
    """
    Liefert statische Stammdaten der Person aus dem Graph urn:kg:G_static:
      - ex:birthDate
      - ex:homePlace
    """
    ds = _ensure_ds()
    piri = f"urn:kg:person:{person_id}"

    q = f"""
    PREFIX ex: <https://example.org/kg#>
    SELECT ?birth ?home
    WHERE {{
      GRAPH <urn:kg:G_static> {{
        OPTIONAL {{ <{piri}> ex:birthDate ?birth . }}
        OPTIONAL {{ <{piri}> ex:homePlace ?home . }}
      }}
    }}
    """

    rows = list(ds.query(q))
    if not rows:
        return {"person": person_id, "profile": {}}

    birth, home = rows[0]
    return {
        "person": person_id,
        "profile": {
            "birth_date": str(birth) if birth else None,
            "home_place": str(home) if home else None,
        },
    }


@app.get("/api/smalltalk/suggest_openers")
def api_smalltalk_suggest_openers(
    person_id: str = Query(..., description="z.B. p-001"),
    k: int = Query(3, ge=1, le=50),
    season: Optional[str] = Query(None, description="Optionaler Season-Hinweis, z.B. 'autumn'"),
):
    """
    Liefert bis zu k kurze Gesprächs-Opener auf Basis der Recent- und Präferenz-Views.
    Antwortform:
      { "person": "<id>", "openers": ["...", "...", ...] }
    """
    ds = _ensure_ds()

    # --- Hilfsfunktion: Topic-Kurzname aus IRI extrahieren ---
    def _short_topic(u: str) -> str:
        if not u:
            return ""
        # bevorzugt das letzte Segment nach ':' (urn:kg:topic:activity -> activity),
        # sonst nach '/' (http://.../Q1799 -> Q1799)
        if ":" in u:
            cand = u.split(":")[-1]
        else:
            cand = u.rsplit("/", 1)[-1]
        return cand.replace("_", " ")

    # --- 1) Recent Topics einsammeln ---
    q_recent = f"""
    PREFIX ex: <https://example.org/kg#>
    SELECT DISTINCT ?topic
    WHERE {{
      GRAPH <urn:kg:view:recent_only:{person_id}> {{
        ?e a ex:Episode ; ex:aboutTopic ?topic .
      }}
    }}
    LIMIT {max(k, 10)}
    """
    recent_rows = list(ds.query(q_recent))
    recent_topics = [str(r[0]) for r in recent_rows]

    # --- 2) Preferences dazu nehmen ---
    q_pref = f"""
    PREFIX ex: <https://example.org/kg#>
    SELECT ?topic ?score
    WHERE {{
      GRAPH <urn:kg:view:preferences:{person_id}> {{
        ?topic ex:confidence ?score .
      }}
    }}
    ORDER BY DESC(?score)
    LIMIT {max(k, 10)}
    """
    pref_rows = list(ds.query(q_pref))
    pref_topics = [str(t) for (t, _s) in pref_rows]

    # --- 3) Merge (Recent zuerst, dann Präferenzen), ohne Duplikate ---
    merged: list[str] = []
    seen = set()
    for lst in (recent_topics, pref_topics):
        for t in lst:
            if t not in seen:
                seen.add(t)
                merged.append(t)

    # --- 4) Opener-Templates bauen ---
    season_hint = f" im {season}" if season else ""
    generic_templates = [
        "Was gibt’s Neues bei {topic}?",
        "Bist du gerade viel bei {topic} unterwegs?",
        "Wie läuft {topic}{season}?",
        "Hattest du zuletzt Zeit für {topic}{season}?",
        "Noch Interesse an {topic}?",
    ]

    openers: list[str] = []
    used = set()

    # Für jedes Topic 1–2 kurze Opener generieren, bis k erreicht ist
    for t in merged:
        if len(openers) >= k:
            break
        name = _short_topic(t) or "dem Thema"
        for tmpl in generic_templates:
            s = tmpl.format(topic=name, season=season_hint)
            if s not in used:
                openers.append(s)
                used.add(s)
                break  # pro Topic nur einen Opener

    # Fallbacks, falls keine Topics gefunden wurden
    if not openers:
        if season:
            openers = [
                f"Wie läuft dein {season} bisher?",
                f"Schon Pläne für den {season}?",
                "Was hat dich diese Woche am meisten beschäftigt?",
            ][:k]
        else:
            openers = [
                "Was hat dich diese Woche am meisten beschäftigt?",
                "Worauf hast du momentan Lust?",
                "Gibt’s etwas, das dir zuletzt besonders Spaß gemacht hat?",
            ][:k]

    return {"person": person_id, "openers": openers[:k]}

# --- Smalltalk-Card Endpoint ---
@app.get("/api/smalltalk/card")
def api_smalltalk_card(
    person_id: str = Query(..., description="z.B. p-001"),
    k: int = Query(5, ge=1, le=50),
    place_qid: Optional[str] = Query(None, description="Optionaler Wikidata QID (z.B. Q1799) für Memory Anchor"),
    season: Optional[str] = Query(None, description="Optional: Season-Filter für Memory Anchor"),
):
    """
    Kompakte Smalltalk-Karte:
      - recent_topics: DISTINCT Topics aus View urn:kg:view:recent_only:{person_id}
      - preferences  : Top-K aus View urn:kg:view:preferences:{person_id} (ex:confidence)
      - last_episodes: letzte k Episoden (aus recent_only-View), absteigend nach ex:validFrom
      - anchor       : Optional letzte Episode zu place_qid (und season) wie /api/memory_anchor
    """
    ds = _ensure_ds()

    # 1) Recent Topics
    q_recent = f"""
    PREFIX ex: <https://example.org/kg#>
    SELECT DISTINCT ?topic
    WHERE {{
      GRAPH <urn:kg:view:recent_only:{person_id}> {{
        ?e a ex:Episode ; ex:aboutTopic ?topic .
      }}
    }}
    LIMIT {k}
    """
    recent_rows = list(ds.query(q_recent))
    recent_topics = [str(r[0]) for r in recent_rows]

    # 2) Preferences (zeitgewichtete Präferenzen-View)
    q_pref = f"""
    PREFIX ex: <https://example.org/kg#>
    SELECT ?topic ?score
    WHERE {{
      GRAPH <urn:kg:view:preferences:{person_id}> {{
        ?topic ex:confidence ?score .
      }}
    }}
    ORDER BY DESC(?score)
    LIMIT {k}
    """
    pref_rows = list(ds.query(q_pref))
    preferences = [{"topic": str(t), "score": str(s)} for (t, s) in pref_rows]

    # 2b) Letzte Episoden (global nach Zeit, aus der recent_only-View)
    q_last = f"""
    PREFIX ex: <https://example.org/kg#>
    SELECT ?e ?vf ?topic
    WHERE {{
      GRAPH <urn:kg:view:recent_only:{person_id}> {{
        ?e a ex:Episode .
      }}
      ?e ex:validFrom ?vf .
      OPTIONAL {{ ?e ex:aboutTopic ?topic . }}
    }}
    ORDER BY DESC(?vf)
    LIMIT {k}
    """
    last_rows = list(ds.query(q_last))
    last_episodes = [
        {"episode": str(e), "valid_from": str(vf), "topic": (str(t) if t is not None else None)}
        for (e, vf, t) in last_rows
    ]

    # Top-Themenliste immer bereitstellen
    top_topics = [p["topic"] for p in preferences]

    # 3) Optionaler Memory Anchor
    anchor = None
    if place_qid:
        place_iri = f"http://www.wikidata.org/entity/{place_qid}"
        if season:
            q_anchor = f"""
            PREFIX ex: <https://example.org/kg#>
            SELECT ?e ?vf
            WHERE {{
              ?p a ex:Person ; ex:hasEpisode ?e .
              FILTER (?p = <urn:kg:person:{person_id}>)
              ?e ex:place <{place_iri}> ;
                 ex:validFrom ?vf ;
                 ex:season "{season}" .
            }}
            ORDER BY DESC(?vf)
            LIMIT 1
            """
        else:
            q_anchor = f"""
            PREFIX ex: <https://example.org/kg#>
            SELECT ?e ?vf
            WHERE {{
              ?p a ex:Person ; ex:hasEpisode ?e .
              FILTER (?p = <urn:kg:person:{person_id}>)
              ?e ex:place <{place_iri}> ;
                 ex:validFrom ?vf .
            }}
            ORDER BY DESC(?vf)
            LIMIT 1
            """
        a_rows = list(ds.query(q_anchor))
        if a_rows:
            e, vf = a_rows[0]
            anchor = {"episode": str(e), "valid_from": str(vf)}

    # final response (immer)
    return {
        "person": person_id,
        "recent_topics": recent_topics,
        "preferences": preferences,
        "top_topics": top_topics,
        "last_episodes": last_episodes,
        "anchor": anchor,
    }


# ----------------------- Boot -----------------------

def main():
    global DB_PATH, DS, AUTO_RELOAD
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True, help="Path to N-Quads dataset file (written by store.serialize(..., format='nquads')).")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--auto-reload", action="store_true", help="Reload dataset from disk before each /sparql query.")
    ap.add_argument("--allow-cors", action="store_true", help="Allow all origins (dev).")
    args = ap.parse_args()

    DB_PATH = str(Path(args.db).resolve())
    AUTO_RELOAD = bool(args.auto_reload)

    if args.allow_cors:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"], allow_credentials=True,
            allow_methods=["*"], allow_headers=["*"],
        )

    # Laden beim Start
    DS = _load_dataset(DB_PATH)

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
