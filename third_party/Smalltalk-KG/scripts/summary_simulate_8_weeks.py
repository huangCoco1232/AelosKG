"""

Simuliert mehrwöchige Multi-Session-Smalltalk-Verläufe aus einem gefilterten
DailyDialog-Subset (topic != "other") und spielt diese durch die lokale
SmalltalkRuntime-Pipeline.

Outputs (pro Run):
  - runs/<run_id>/turns.jsonl    (Turn-level Logs, 1 JSON pro Zeile)
  - runs/<run_id>/summary.json   (Aggregierte Kennzahlen + Parameter)
  - runs/<run_id>/kg_store.nq    (lokaler KG-Store für diesen Run; optional überschreibbar)

Voraussetzungen:
  - gefiltertes Dataset: data/dailydialog_kg_inputs/dailydialog_filtered_all.jsonl
  - Projektmodule:
      src.kg_store.backends.rdflib_store.RDFLibSQLiteStore
      src.kg_pipeline.smalltalk_runtime.SmalltalkRuntime, SmalltalkTurnInput

Beispiel-Run:
  python simulate_smalltalk_8weeks.py --persons 10 --weeks 8 --sessions_per_week 3 \
      --turns_per_session 12 --progress_every 250

Hinweis:
  - Wenn openai_model=None ist, läuft die Pipeline typischerweise lokal/schnell.
  - Mit aktivem LLM-Call kann der Durchsatz stark variieren; Progress/ETA bleibt aber hilfreich.
"""

from __future__ import annotations

import argparse
import sys
import json
import random
import statistics
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.kg_store.backends.rdflib_store import RDFLibSQLiteStore
from src.kg_pipeline.smalltalk_runtime import SmalltalkRuntime, SmalltalkTurnInput


# -----------------------------
# Konfig / Datenstrukturen
# -----------------------------

@dataclass(frozen=True)
class SimConfig:
    persons: int
    weeks: int
    sessions_per_week: int
    turns_per_session: int

    repeat_prob: float              # Wahrscheinlichkeit, eins der letzten m Topics zu wiederholen
    repeat_memory_m: int            # m = wie viele letzte Topics als Kandidaten gelten

    preference_inject_prob: float   # pro Session: Wahrscheinlichkeit, ein Präferenzsignal einzustreuen
    noise_prob: float               # pro Turn: Wahrscheinlichkeit für "Noise" (z.B. kontradiktorisch)

    seed: int
    start_utc: datetime
    session_gap_hours: int          # Abstand zwischen Sessions (für Timestamps)

    dataset_jsonl: Path
    out_root: Path
    store_path: Optional[Path]      # wenn None: pro Run runs/<run_id>/kg_store.nq

    configs_dir: str
    openai_model: Optional[str]

    progress_every: int             # alle N Turns Fortschritt/ETA ausgeben (0 deaktiviert)
    log_sessions: bool              # optional: Session-Ende loggen


def parse_args() -> SimConfig:
    p = argparse.ArgumentParser()

    p.add_argument("--persons", type=int, default=10)
    p.add_argument("--weeks", type=int, default=8)
    p.add_argument("--sessions_per_week", type=int, default=3)
    p.add_argument("--turns_per_session", type=int, default=12)

    p.add_argument("--repeat_prob", type=float, default=0.55)
    p.add_argument("--repeat_memory_m", type=int, default=5)

    p.add_argument("--preference_inject_prob", type=float, default=0.35)
    p.add_argument("--noise_prob", type=float, default=0.03)

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--start_utc", type=str, default="2025-09-01T09:00:00Z")
    p.add_argument("--session_gap_hours", type=int, default=18)

    p.add_argument(
        "--dataset_jsonl",
        type=str,
        default="data/dailydialog_kg_inputs/dailydialog_filtered_all.jsonl",
    )

    p.add_argument("--out_root", type=str, default="runs")
    p.add_argument(
        "--store_path",
        type=str,
        default=None,
        help="Optional. Wenn gesetzt: persistenter Store-Pfad. Wenn nicht gesetzt: runs/<run_id>/kg_store.nq",
    )
    p.add_argument("--configs_dir", type=str, default="configs")
    p.add_argument("--openai_model", type=str, default=None)

    p.add_argument("--progress_every", type=int, default=250)
    p.add_argument("--log_sessions", action="store_true")

    args = p.parse_args()

    start = args.start_utc.strip()
    if start.endswith("Z"):
        start = start[:-1] + "+00:00"
    start_dt = datetime.fromisoformat(start).astimezone(timezone.utc)

    store_path = Path(args.store_path) if args.store_path else None

    return SimConfig(
        persons=args.persons,
        weeks=args.weeks,
        sessions_per_week=args.sessions_per_week,
        turns_per_session=args.turns_per_session,
        repeat_prob=args.repeat_prob,
        repeat_memory_m=args.repeat_memory_m,
        preference_inject_prob=args.preference_inject_prob,
        noise_prob=args.noise_prob,
        seed=args.seed,
        start_utc=start_dt,
        session_gap_hours=args.session_gap_hours,
        dataset_jsonl=Path(args.dataset_jsonl),
        out_root=Path(args.out_root),
        store_path=store_path,
        configs_dir=args.configs_dir,
        openai_model=args.openai_model,
        progress_every=args.progress_every,
        log_sessions=bool(args.log_sessions),
    )


# -----------------------------
# Daten laden: Utterance Pool
# -----------------------------

def load_utterance_pool(dataset_jsonl: Path) -> Dict[str, List[Dict[str, Any]]]:
    """
    Liest euer gefiltertes DailyDialog-Subset (topic != 'other') und gruppiert
    Utterances nach topic_pred.
    Erwartet Felder: text, topic_pred (wie in eurem Filter-Skript).
    """
    if not dataset_jsonl.exists():
        raise FileNotFoundError(f"Dataset JSONL not found: {dataset_jsonl}")

    by_topic: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    with dataset_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            topic = rec.get("topic_pred")
            text = (rec.get("text") or "").strip()
            if not topic or not text:
                continue
            by_topic[topic].append(rec)

    # Defensive: Entferne leere Topics
    by_topic = {t: rs for t, rs in by_topic.items() if rs}
    if not by_topic:
        raise ValueError("Utterance pool is empty. Check your filtered dataset.")

    return by_topic


# -----------------------------
# Präferenz-Templates (minimal)
# -----------------------------

def preference_templates(surface: str, polarity: str) -> str:
    """
    Minimalistische Präferenz-Templates (ohne PII).
    polarity: 'like' | 'dislike'
    """
    like = [
        f"I really like {surface}.",
        f"I enjoy {surface} a lot.",
        f"{surface} always makes me feel good.",
    ]
    dislike = [
        f"I don't like {surface}.",
        f"I really dislike {surface}.",
        f"{surface} is not for me.",
    ]
    return random.choice(like if polarity == "like" else dislike)


def topic_label_for_preference(topic_key: str) -> str:
    """
    Optional: schönerer Topic-Name für Präferenzsätze.
    Wenn eure topic_pred schon 'food-drink' etc. ist, könnt ihr das hier glätten.
    """
    mapping = {
        "food-drink": "tea",
        "weather": "cold weather",
        "music": "music",
        "sleep": "sleep",
        "health": "my health",
        "pain": "pain",
        "family": "family",
        "hobby": "my hobbies",
        "place-memory": "my hometown",
        "social-contact": "talking with people",
        "media": "watching TV",
        "loneliness": "feeling lonely",
        "activity": "going for walks",
        "daily-routine": "my daily routine",
        "pet": "pets",
        "work-history": "my work",
        "home-memory": "my old home",
        "mobility": "walking",
        "mood": "my mood",
    }
    return mapping.get(topic_key, topic_key)


# -----------------------------
# Topic-Sampling Logik
# -----------------------------

def sample_topic(topics: List[str], recent: deque[str], repeat_prob: float) -> str:
    """
    Mit Wahrscheinlichkeit repeat_prob: sample aus recent,
    sonst: sample aus allen topics.
    """
    if recent and random.random() < repeat_prob:
        return random.choice(list(recent))
    return random.choice(topics)


# -----------------------------
# Quantile Utility (p50/p95)
# -----------------------------

def percentile(values: List[float], p: float) -> float:
    if not values:
        return float("nan")
    xs = sorted(values)
    k = (len(xs) - 1) * p
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    if f == c:
        return xs[f]
    return xs[f] + (k - f) * (xs[c] - xs[f])


# -----------------------------
# Hauptsimulation
# -----------------------------

def main() -> None:
    cfg = parse_args()
    random.seed(cfg.seed)

    utter_pool = load_utterance_pool(cfg.dataset_jsonl)
    topics = sorted(utter_pool.keys())

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + f"_seed{cfg.seed}"
    out_dir = cfg.out_root / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # pro Run separaten Store nutzen (Reviewer-freundlich, keine Run-Kontamination)
    store_path = cfg.store_path or (out_dir / "kg_store.nq")
    store_path.parent.mkdir(parents=True, exist_ok=True)

    store = RDFLibSQLiteStore(str(store_path), persist=True)

    rt = SmalltalkRuntime(
        store=store,
        configs_dir=cfg.configs_dir,
        openai_model=cfg.openai_model,
    )

    turns_path = out_dir / "turns.jsonl"
    summary_path = out_dir / "summary.json"

    total_turns = cfg.persons * cfg.weeks * cfg.sessions_per_week * cfg.turns_per_session

    print(f"[RUN] run_id={run_id}")
    print(f"[RUN] total_turns={total_turns} | persons={cfg.persons} | weeks={cfg.weeks} | "
          f"sessions/week={cfg.sessions_per_week} | turns/session={cfg.turns_per_session}")
    print(f"[RUN] dataset={cfg.dataset_jsonl} | topics={len(topics)}")
    print(f"[RUN] store_path={store_path}")
    if cfg.openai_model:
        print(f"[RUN] openai_model={cfg.openai_model}")
    else:
        print("[RUN] openai_model=None (lokal/ohne externen LLM-Call, sofern eure Runtime so konfiguriert ist)")
    if cfg.progress_every <= 0:
        print("[RUN] progress disabled")
    else:
        print(f"[RUN] progress_every={cfg.progress_every}")

    # Kennzahlen
    topic_counts_intended = Counter()
    repeat_turns = 0
    preference_sessions_injected = 0
    noise_turns_injected = 0
    lat_handle_turn_ms: List[float] = []

    # Personen-spezifische "stable preferences" (Topic -> like/dislike)
    # Minimal: pro Person 2 Topics mit fester Polarität (wenn weniger Topics: entsprechend weniger)
    person_prefs: Dict[str, Dict[str, str]] = {}
    for p_idx in range(cfg.persons):
        pid = f"p-{p_idx:03d}"
        pref_topics = random.sample(topics, k=min(2, len(topics)))
        prefs: Dict[str, str] = {t: random.choice(["like", "dislike"]) for t in pref_topics}
        person_prefs[pid] = prefs

    # Simulation
    t_run0 = time.perf_counter()
    current_time = cfg.start_utc
    done_turns = 0

    with turns_path.open("w", encoding="utf-8") as f_out:
        for p_idx in range(cfg.persons):
            person_id = f"p-{p_idx:03d}"
            prefs = person_prefs[person_id]

            # Pro Person: eigener "recent topics" Buffer, der Wiederaufnahmen steuert
            recent_topics = deque(maxlen=cfg.repeat_memory_m)

            for w in range(cfg.weeks):
                for s in range(cfg.sessions_per_week):
                    session_id = f"{person_id}-w{w+1:02d}-s{s+1:02d}"

                    # Session-start: evtl. Präferenzsignal injizieren
                    pref_topic_key: Optional[str] = None
                    pref_polarity: Optional[str] = None
                    if prefs and (random.random() < cfg.preference_inject_prob):
                        pref_topic_key = random.choice(list(prefs.keys()))
                        pref_polarity = prefs[pref_topic_key]
                        preference_sessions_injected += 1

                    for t in range(cfg.turns_per_session):
                        turn_id = f"{session_id}-t{t+1:03d}"

                        # Topic wählen (mit Wiederaufnahmen)
                        topic_key = sample_topic(topics, recent_topics, cfg.repeat_prob)
                        intended_topic = topic_key
                        topic_counts_intended[intended_topic] += 1

                        # Wiederholung zählen (wenn Topic in recent liegt; Proxy für "Wiederaufnahme")
                        if recent_topics and intended_topic in recent_topics:
                            repeat_turns += 1

                        # Text erzeugen: entweder Präferenzsatz (kontrolliert) oder Pool-Satz
                        is_preference_turn = False
                        is_noise_turn = False

                        if pref_topic_key and pref_polarity and t == 0:
                            is_preference_turn = True
                            intended_topic = pref_topic_key
                            surface = topic_label_for_preference(pref_topic_key)
                            text = preference_templates(surface, pref_polarity)
                        else:
                            rec = random.choice(utter_pool[intended_topic])
                            text = rec["text"]

                        # Noise: selten kontradiktorische Präferenz (nur wenn prefs existieren)
                        if prefs and (random.random() < cfg.noise_prob):
                            is_noise_turn = True
                            noise_turns_injected += 1
                            noise_topic = random.choice(list(prefs.keys()))
                            noise_surface = topic_label_for_preference(noise_topic)
                            inv = "dislike" if prefs[noise_topic] == "like" else "like"
                            text = preference_templates(noise_surface, inv)
                            intended_topic = noise_topic

                        # Update recent topics
                        recent_topics.append(intended_topic)

                        # Pipeline-Call
                        inp = SmalltalkTurnInput(
                            person_id=person_id,
                            session_id=session_id,
                            turn_id=turn_id,
                            text=text,
                            lang="en",
                            timestamp=current_time.isoformat(),
                        )

                        t_call0 = time.perf_counter()
                        out = rt.handle_turn(inp)
                        t_call1 = time.perf_counter()

                        lat_ms = (t_call1 - t_call0) * 1000.0
                        lat_handle_turn_ms.append(lat_ms)

                        # top topic (falls vorhanden)
                        topics_out = (out.kg_context or {}).get("topics") or []
                        top_topic_iri = topics_out[0].get("topic_iri") if topics_out else None

                        # Log pro Turn
                        f_out.write(
                            json.dumps(
                                {
                                    "person_id": person_id,
                                    "session_id": session_id,
                                    "turn_id": turn_id,
                                    "timestamp_utc": current_time.isoformat(),
                                    "text": text,
                                    "intended_topic": intended_topic,
                                    "flags": {
                                        "preference_turn": is_preference_turn,
                                        "noise_turn": is_noise_turn,
                                    },
                                    "reply_text": out.reply_text,
                                    "retrieval_top_topic_iri": top_topic_iri,
                                    "lat_handle_turn_ms": lat_ms,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )

                        # Fortschritt / ETA
                        done_turns += 1
                        if cfg.progress_every > 0 and (done_turns % cfg.progress_every == 0):
                            elapsed = time.perf_counter() - t_run0
                            rate = done_turns / elapsed if elapsed > 0 else 0.0
                            remaining = total_turns - done_turns
                            eta_sec = remaining / rate if rate > 0 else float("inf")
                            print(
                                f"[PROGRESS] {done_turns}/{total_turns} turns "
                                f"({done_turns/total_turns*100:5.1f}%) | "
                                f"{rate:7.1f} turns/s | ETA ~ {eta_sec/60.0:6.1f} min"
                            )
                            f_out.flush()

                        # Zeit fortschreiben: innerhalb einer Session gleichmäßig
                        current_time += timedelta(minutes=5)

                    # nach Session: größerer Abstand (Multi-Session über Wochen)
                    current_time += timedelta(hours=cfg.session_gap_hours)

                    if cfg.log_sessions:
                        print(f"[SESSION] {person_id} {session_id} done.")

    elapsed = time.perf_counter() - t_run0

    # Summary schreiben (harte Zahlen für Paper)
    summary = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "persons": cfg.persons,
            "weeks": cfg.weeks,
            "sessions_per_week": cfg.sessions_per_week,
            "turns_per_session": cfg.turns_per_session,
            "repeat_prob": cfg.repeat_prob,
            "repeat_memory_m": cfg.repeat_memory_m,
            "preference_inject_prob": cfg.preference_inject_prob,
            "noise_prob": cfg.noise_prob,
            "seed": cfg.seed,
            "start_utc": cfg.start_utc.isoformat(),
            "session_gap_hours": cfg.session_gap_hours,
            "dataset_jsonl": str(cfg.dataset_jsonl),
            "store_path": str(store_path),
            "configs_dir": cfg.configs_dir,
            "openai_model": cfg.openai_model,
            "progress_every": cfg.progress_every,
            "log_sessions": cfg.log_sessions,
        },
        "counts": {
            "total_turns": total_turns,
            "repeat_turns": repeat_turns,
            "repeat_share": (repeat_turns / total_turns) if total_turns else None,
            "preference_sessions_injected": preference_sessions_injected,
            "noise_turns_injected": noise_turns_injected,
            "topics_available": len(topics),
        },
        "topic_distribution_intended": dict(topic_counts_intended),
        "latency_handle_turn_ms": {
            "mean": statistics.mean(lat_handle_turn_ms) if lat_handle_turn_ms else None,
            "p50": percentile(lat_handle_turn_ms, 0.50),
            "p95": percentile(lat_handle_turn_ms, 0.95),
            "max": max(lat_handle_turn_ms) if lat_handle_turn_ms else None,
        },
        "runtime": {
            "elapsed_sec": elapsed,
            "throughput_turns_per_sec": (total_turns / elapsed) if elapsed > 0 else None,
        },
        "outputs": {
            "turns_jsonl": str(turns_path),
            "summary_json": str(summary_path),
            "kg_store": str(store_path),
        },
    }

    with summary_path.open("w", encoding="utf-8") as f_sum:
        json.dump(summary, f_sum, ensure_ascii=False, indent=2)

    print(f"[OK] Wrote: {turns_path}")
    print(f"[OK] Wrote: {summary_path}")
    if elapsed > 0:
        print(f"[OK] Elapsed: {elapsed:.2f}s | Turns: {total_turns} | Throughput: {total_turns/elapsed:.2f}/s")
    else:
        print(f"[OK] Elapsed: {elapsed:.2f}s | Turns: {total_turns}")


if __name__ == "__main__":
    main()