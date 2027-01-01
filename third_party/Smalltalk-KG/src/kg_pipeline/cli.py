from __future__ import annotations
import argparse, json, os, sys, time
from typing import List, Dict, Any, Iterable
from .models import Turn
from .utils.topics import TopicMapper
from .utils.resolver import PlaceResolver
from .extractors.constrained import ConstrainedLLMExtractor
from .validators.shacl import SHACLValidator
from .insert_queue import write_jsonld
from .utils.logging_metrics import NDJSONLogger, Metrics, EVENT, STAGE


def _iter_json_entities(text: str) -> Iterable[dict]:
    """
    Robust parser:
    - akzeptiert NDJSON (1 Objekt pro Zeile),
    - JSON-Array ([{...}, {...}]),
    - oder mehrere Objekte/Arrays hintereinander, auch mit 'Geräuschen' dazwischen.
    Nutzt einen kleinen State-Maschinen-Scanner, der Strings/Braces korrekt balanciert.
    """
    s = text.lstrip()
    # Quick path: komplette Datei ist ein gültiges JSON-Array
    if s.startswith("["):
        try:
            data = json.loads(s)
            if isinstance(data, list):
                for obj in data:
                    if obj is not None:
                        yield obj
                return
        except json.JSONDecodeError:
            pass  # Fallback auf Streaming unten

    i = 0
    n = len(text)
    in_str = False
    escape = False
    depth = 0
    start = None
    opener = None
    while i < n:
        ch = text[i]

        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            i += 1
            continue

        # nicht im String:
        if ch == '"':
            in_str = True
            if depth == 0:
                # String außerhalb eines JSON-Docs ignorieren
                i += 1
                continue
            i += 1
            continue

        if depth == 0:
            # Suche nach Beginn einer JSON-Entity
            if ch in "{[":
                depth = 1
                start = i
                opener = ch
            i += 1
            continue

        # depth > 0
        if ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0 and start is not None:
                segment = text[start : i + 1]
                try:
                    obj = json.loads(segment)
                    if isinstance(obj, list):
                        for el in obj:
                            if el is not None:
                                yield el
                    else:
                        yield obj
                except json.JSONDecodeError:
                    # Segment konnte nicht geparst werden -> ignorieren
                    pass
                start = None
                opener = None
        i += 1

    # Zusätzlich: NDJSON-Zeilen einzeln versuchen (falls oben nichts gefunden wurde)
    if start is None:
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                yield obj
            except json.JSONDecodeError:
                continue


def _iter_turns(path: str) -> Iterable[dict]:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    yield from _iter_json_entities(text)


def process_file(
    path: str,
    configs_dir: str,
    outbox_dir: str,
    logs_path: str,
    model_version: str,
    prompt_id: str,
    time_delta_merge_hours: int = 48,
    persist_fuzzy_places: bool = False,
    places_pending: str | None = None,
    quality_gate_strict: bool = False,
):
    topic_mapper = TopicMapper.from_file(os.path.join(configs_dir, "topics.json"))
    resolver = PlaceResolver.from_file(
        os.path.join(configs_dir, "places.json"),
        auto_persist=persist_fuzzy_places,
        pending_path=places_pending,
    )
    extractor = ConstrainedLLMExtractor(
        topic_mapper, resolver, model_version=model_version, prompt_id=prompt_id
    )
    validator = SHACLValidator(
        os.path.join(os.path.dirname(__file__), "schemas", "episode_candidate.schema.json")
    )
    logger = NDJSONLogger(logs_path)
    metrics = Metrics()

    candidates: List[Dict[str, Any]] = []

    for obj in _iter_turns(path):
        # Skip, wenn keine dict-Struktur
        if not isinstance(obj, dict):
            continue

        turn = Turn(**obj)
        metrics.turns += 1

        t0 = time.perf_counter()
        try:
            cand = extractor.extract(turn)
            extraction_ms = (time.perf_counter() - t0) * 1000.0
            metrics.extraction_ms_samples.append(extraction_ms)
            logger.log(
                person_id=turn.person_id,
                turn_id=turn.turn_id,
                stage=STAGE["EXTRACTION"],
                event=EVENT["CANDIDATE_PRODUCED"],
                latency_ms=extraction_ms,
                detail={"episode_id": cand["episode_id"]},
            )

            t1 = time.perf_counter()
            # (Normalization wäre hier, falls zusätzlich nötig)
            normalize_ms = (time.perf_counter() - t1) * 1000.0
            metrics.normalize_ms_samples.append(normalize_ms)
            logger.log(
                person_id=turn.person_id,
                turn_id=turn.turn_id,
                stage=STAGE["NORMALIZE"],
                event=EVENT["CANDIDATE_PRODUCED"],
                latency_ms=normalize_ms,
            )

            t2 = time.perf_counter()
            ok, errs = validator.validate(cand)
            validate_ms = (time.perf_counter() - t2) * 1000.0
            metrics.validate_ms_samples.append(validate_ms)
            if not ok:
                metrics.shacl_rejects += 1
                logger.log(
                    person_id=turn.person_id,
                    turn_id=turn.turn_id,
                    stage=STAGE["VALIDATE"],
                    event=EVENT["SHACL_VIOLATION"],
                    latency_ms=validate_ms,
                    error_type=EVENT["SHACL_VIOLATION"],
                    detail={"errors": errs},
                )
                continue

            candidates.append(cand)
            metrics.candidates += 1
        except Exception as e:
            metrics.off_schema += 1
            logger.log(
                person_id=obj.get("person_id", ""),
                turn_id=obj.get("turn_id", ""),
                stage=STAGE["EXTRACTION"],
                event=EVENT["OFF_SCHEMA_JSON"],
                error_type=EVENT["OFF_SCHEMA_JSON"],
                detail={"error": str(e)},
            )
            continue

    # De-dup
    before = len(candidates)
    merged = None
    try:
        merged = __import__(
            "src.kg_pipeline.dedup", fromlist=["merge_candidates"]
        ).merge_candidates(candidates, resolver, time_delta_hours=time_delta_merge_hours)
    except Exception as e:
        logger.log(
            person_id="",
            turn_id="",
            stage=STAGE["DEDUP"],
            event=EVENT["TYPE_CAST_FAIL"],
            error_type=str(e),
        )
        merged = candidates

    merges_count = max(0, before - len(merged))
    metrics.merges = merges_count
    if merges_count:
        logger.log(
            person_id="",
            turn_id="",
            stage=STAGE["DEDUP"],
            event=EVENT["DEDUP_MERGED"],
            detail={"merged_count": merges_count},
        )

    # Insert
    for ep in merged:
        try:
            p = write_jsonld(ep, outbox_dir)
            logger.log(
                person_id=ep["person_id"],
                turn_id=ep["provenance"]["turn_id"],
                stage=STAGE["INSERT"],
                event=EVENT["INSERT_OK"],
                detail={"path": p},
            )
        except Exception as e:
            logger.log(
                person_id=ep.get("person_id", ""),
                turn_id=ep.get("provenance", {}).get("turn_id", ""),
                stage=STAGE["INSERT"],
                event=EVENT["INSERT_FAIL"],
                error_type=EVENT["INSERT_FAIL"],
                detail={"error": str(e)},
            )

    rates = metrics.rates()
    summary = {
        **rates,
        "turns": metrics.turns,
        "candidates": len(candidates),
        "merged_count": len(merged),
        "gates": {
            "OffSchemaRate<0.05": rates["OffSchemaRate"] < 0.05,
            "SHACLRejectRate<0.10": rates["SHACLRejectRate"] < 0.10,
            "Coverage>0.30": rates["Coverage"] > 0.30,
            "p95ExtractionMs<150": rates["p95ExtractionMs"] < 150.0,
        },
    }
    print(json.dumps(summary, indent=2))

    if quality_gate_strict:
        if not all(summary["gates"].values()):
            sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description="KG Episode Extraction Pipeline CLI")
    ap.add_argument("--input-jsonl", required=True)
    ap.add_argument("--configs-dir", default="configs")
    ap.add_argument("--outbox-dir", default="outbox")
    ap.add_argument("--logs-path", default="logs/pipeline.ndjson")
    ap.add_argument("--model-version", default="extractor-1.0")
    ap.add_argument("--prompt-id", default="extract_episode_v1")
    ap.add_argument("--merge-hours", type=int, default=48)
    ap.add_argument("--persist-fuzzy-places", action="store_true")
    ap.add_argument("--places-pending", default="configs/places_pending.ndjson")
    ap.add_argument("--quality-gate-strict", action="store_true")

    args = ap.parse_args()
    process_file(
        args.input_jsonl,
        args.configs_dir,
        args.outbox_dir,
        args.logs_path,
        args.model_version,
        args.prompt_id,
        time_delta_merge_hours=args.merge_hours,
        persist_fuzzy_places=args.persist_fuzzy_places,
        places_pending=args.places_pending,
        quality_gate_strict=args.quality_gate_strict,
    )


if __name__ == "__main__":
    main()
