from __future__ import annotations
import argparse, json, glob, time
from typing import List, Dict, Any, Set
from pathlib import Path

from .backends.rdflib_store import RDFLibSQLiteStore

def _iter_episode_files(patterns: List[str]) -> List[str]:
    files: List[str] = []
    for pat in patterns:
        files.extend(glob.glob(pat, recursive=True))
    return sorted(set(files))

def _read_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def _normalize_episode_json(obj: Dict[str, Any]) -> Dict[str, Any]:
    """
    Akzeptiert Outbox-JSON-LD (mit @id) und wandelt in das interne
    Format um, das der Store erwartet (episode_id, person_id, topic, ...).
    Ist episode_id schon vorhanden, wird unverändert zurückgegeben.
    """
    if "episode_id" in obj:
        return obj

    # Episode-ID aus @id herleiten: urn:kg:episode:e-... -> e-...
    if "@id" in obj and isinstance(obj["@id"], str):
        _id = obj["@id"]
        if _id.startswith("urn:kg:episode:"):
            episode_id = _id[len("urn:kg:episode:") :]
        else:
            # Fallback: vollständige ID als episode_id verwenden
            episode_id = _id
    else:
        raise KeyError("episode_id")

    # übrige Felder möglichst direkt übernehmen
    person_id  = obj.get("person_id")
    topic      = obj.get("topic") or {}
    qualifiers = obj.get("qualifiers") or {}
    valid_from = obj.get("valid_from") or obj.get("ex:validFrom") or obj.get("prov:generatedAtTime")
    valid_to   = obj.get("valid_to")   or obj.get("ex:validTo")   or valid_from
    provenance = obj.get("provenance") or {}

    if not person_id:
        raise KeyError("person_id")
    if not valid_from:
        raise KeyError("valid_from")

    # leichte Typ-Normalisierung (hilft SHACL)
    if "level" in qualifiers:
        try: qualifiers["level"] = int(qualifiers["level"])
        except Exception: pass
    if "trend" in qualifiers:
        try: qualifiers["trend"] = int(qualifiers["trend"])
        except Exception: pass
    if "confidence" in qualifiers:
        try: qualifiers["confidence"] = float(qualifiers["confidence"])
        except Exception: pass

    return {
        "episode_id": episode_id,
        "person_id": person_id,
        "topic": topic,
        "qualifiers": qualifiers,
        "valid_from": valid_from,
        "valid_to": valid_to,
        "provenance": provenance,
    }

def main():
    ap = argparse.ArgumentParser(description="KG Store Ingest CLI")
    ap.add_argument("--in", dest="inputs", nargs="+", required=True,
                    help='Glob-Pattern(s), z.B. "outbox/G_*/*.jsonld"')
    ap.add_argument("--backend", default="sqlite", choices=["sqlite"])
    ap.add_argument("--db", default="data/kg.sqlite")
    ap.add_argument("--rebuild-views", action="store_true")
    ap.add_argument("--view-window-days", type=int, default=14)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--log-path", default="logs/kg_store_cli.ndjson")
    args = ap.parse_args()

    Path(args.db).parent.mkdir(parents=True, exist_ok=True)
    Path(args.log_path).parent.mkdir(parents=True, exist_ok=True)

    store = RDFLibSQLiteStore(args.db, persist=(not args.dry_run), logs_path=args.log_path)

    files = _iter_episode_files(args.inputs)
    if not files:
        print("[]")
        return

    persons: Set[str] = set()
    results: List[Dict[str, Any]] = []

    t0 = time.perf_counter()
    for fp in files:
        try:
            raw = _read_json(fp)
            ep  = _normalize_episode_json(raw)
            if ep.get("person_id"):
                persons.add(ep["person_id"])

            if args.dry_run:
                try:
                    store.upsert_episode(ep)  # validiert via SHACL, wird aber nicht persistiert
                except Exception as e:
                    results.append({"path": fp, "error": str(e)})
                continue

            r = store.upsert_episode(ep)
            results.append({"path": fp, "result": r.__dict__})
        except Exception as e:
            results.append({"path": fp, "error": str(e)})

    if args.rebuild_views:
        for pid in sorted(p for p in persons if p):
            store.ensure_views(pid, window_days=args.view_window_days)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    out = {
        "files": len(files),
        "writes": sum(1 for r in results if "result" in r),
        "errors": [r for r in results if "error" in r],
        "elapsed_ms": elapsed_ms
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
