# src/kg_store/smalltalk_engine.py
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional, List, Dict, Tuple, Any  # <-- FIX: Any added
from collections import defaultdict
import time

from rdflib import URIRef, Namespace

from .backends.rdflib_store import RDFLibSQLiteStore

EX = Namespace("https://example.org/kg#")

# LISSA-inspired emotional intensity per topic label:
# 1 = easy, 2 = medium, 3 = hard
TOPIC_INTENSITY: Dict[str, int] = {
    "weather": 1,
    "activity": 1,
    "hobby": 1,
    "pet": 1,
    "food-drink": 1,
    "media": 1,
    "music": 1,
    "daily-routine": 1,
    "social-contact": 1,
    "childhood": 1,

    "place-memory": 2,
    "family": 2,
    "health-light": 2,
    "sleep": 2,
    "mobility": 2,
    "home-memory": 2,
    "work-history": 2,

    "mood": 3,
    "pain": 3,
    "loneliness": 3,
}

# Short, static self-disclosure snippets per topic (user-facing English text)
SELF_DISCLOSURE_SNIPPETS: Dict[str, str] = {
    "weather": "Sometimes I also notice how much the weather can influence my own mood.",
    "hobby": "I also like it when there is something small I can still enjoy in everyday life.",
    "pet": "As a child, I really loved our family dog because we often went for walks together.",
    "music": "For me, music often brings back a lot of memories as well.",
    "place-memory": "I also like to think back to certain places from earlier in my life.",
    "food-drink": "For me, a good cup of coffee or tea can make the day feel a bit nicer.",
    "social-contact": "I also enjoy it when I can have a calm conversation with someone.",
}


@dataclass
class SmalltalkContext:
    """
    Kontext für Smalltalk-Ranking:
    - person_id: Pflicht
    - current_topic_iri: aktuelles Gesprächsthema (falls erkannt)
    - season: z.B. "winter", "autumn"
    - place_qid: Wikidata QID, z.B. "Q1799"
    - recent_topics_session: Topics aus der aktuellen Session (für Novelty/Redundanz)
    - session_index: 1 = erste Session, 2 = zweite, ...
    - session_id: ID der aktuellen Session (für einmalige Self-Disclosure)
    """
    person_id: str
    current_topic_iri: Optional[str] = None
    season: Optional[str] = None
    place_qid: Optional[str] = None
    recent_topics_session: Optional[List[str]] = None
    session_index: Optional[int] = None
    session_id: Optional[str] = None


@dataclass
class SmalltalkCandidate:
    """
    A topic candidate for small talk:
    - episodic_score: score from time-decayed preferences view
    - last_valid_from / last_episode_iri: last episode for this topic
    - last_season / last_place_qid: metadata of the last episode
    - episode_count: how often the topic occurred in total
    - cluster_id: high-level cluster (e.g., "weather", "activity")
    - final_score: overall score after context-aware ranking
    - emotional_intensity: LISSA-style emotional intensity (1=easy, 2=medium, 3=hard)
    """
    topic_iri: str
    episodic_score: float
    last_valid_from: Optional[datetime]
    last_episode_iri: Optional[str]
    last_season: Optional[str]
    last_place_qid: Optional[str]
    episode_count: int = 0
    cluster_id: Optional[str] = None
    final_score: float = 0.0
    emotional_intensity: int = 1


class SmalltalkEngine:
    """
    Core engine for context-sensitive small talk retrieval.

    Responsibilities:
    - Aggregation of episodes per topic (including preferences view with time decay)
    - Context-aware ranking (episodic + context + novelty - redundancy)
    - Diversity/serendipity (max N per topic cluster)
    - Generation of simple small talk openers (text templates)

    The engine uses RDFLibSQLiteStore as a backend but is otherwise
    independent from FastAPI or specific LLM implementations.
    """

    def __init__(self, store: RDFLibSQLiteStore):
        self.store = store
        # Track in which sessions we already used a self-disclosing snippet
        self._self_disclosure_sessions: set[str] = set()

        # NOTE: cache stores lightweight rows; we rehydrate candidates on read
        self._topic_state_cache: Dict[str, Tuple[int, List[Dict[str, Any]]]] = {}

        # PERF ONLY:
        # Optional refresh throttling for ensure_views (defaults to 0.0 => identical behavior).
        # If you set this to >0 (e.g., 0.5 or 1.0), repeated retrieval calls for the same
        # person_id within that interval will skip ensure_views.
        self.refresh_min_interval_s: float = 0.0
        self._last_views_refresh_monotonic: Dict[str, float] = {}

        # PERF ONLY: pre-bind frequently used predicates
        self._P_CONF = EX.confidence
        self._P_TOPIC = EX.aboutTopic
        self._P_VALID_FROM = EX.validFrom
        self._P_SEASON = EX.season
        self._P_PLACE = EX.place

    # ----------------- Helper functions -----------------

    def _parse_iso(self, s: str) -> datetime:
        s = s.replace("Z", "+00:00")
        return datetime.fromisoformat(s).astimezone(timezone.utc)

    def _topic_label(self, topic_iri: str) -> str:
        """
        Extracts the topic label from an IRI or CURIE, e.g.:
        - https://example.org/kg#weather -> weather
        - kg:weather -> weather
        """
        if "#" in topic_iri:
            return topic_iri.rsplit("#", 1)[-1]
        return topic_iri.split(":")[-1]

    def _max_intensity_for_session(self, session_index: Optional[int]) -> int:
        """
        LISSA-inspired intensity progression:
        - Session 1–2: only intensity 1 (easy)
        - Session 3–6: up to intensity 2 (medium)
        - Session 7+: up to intensity 3 (hard)
        If no session index is provided, allow all intensities.

        Hinweis: das eigentliche Gating über emotional_intensity
        ist aktuell im Ranking deaktiviert (nur noch Basis-Score).
        """
        if session_index is None:
            return 3
        if session_index <= 2:
            return 1
        if session_index <= 6:
            return 2
        return 3

    def _cluster_for_topic(self, topic_iri: str) -> str:
        """
        Simple mapping from topic IRI to cluster ID for diversity.
        Gerontology-focused clusters.

        PERF ONLY: identical mapping as before, but without redundant checks.
        """
        s = topic_iri

        if s.endswith("weather"):
            return "weather"
        if s.endswith("activity"):
            return "activity"
        if s.endswith("hobby"):
            return "hobby"
        if s.endswith("place-memory"):
            return "place-memory"
        if s.endswith("sleep"):
            return "sleep"
        if s.endswith("health-light"):
            return "health"
        if s.endswith("mobility"):
            return "mobility"
        if s.endswith("social-contact"):
            return "social"
        if s.endswith("daily-routine"):
            return "daily-routine"
        if s.endswith("family"):
            return "family"
        if s.endswith("mood"):
            return "mood"
        if s.endswith("pain"):
            return "health"
        if s.endswith("loneliness"):
            return "social"
        if s.endswith("music"):
            return "music"
        if s.endswith("media"):
            return "media"
        if s.endswith("food-drink"):
            return "food-drink"
        if s.endswith("pet"):
            return "pet"
        # NOTE: place-memory was checked twice previously; duplicate removed above (same behavior)
        if s.endswith("home-memory"):
            return "place-memory"
        if s.endswith("work-history"):
            return "biography"
        return "other"

    # ----------------- PERF: view refresh helper -----------------

    def _maybe_ensure_views(self, person_id: str) -> None:
        """
        PERF ONLY.
        Default behavior is identical (refresh_min_interval_s == 0.0 => always ensure_views).
        """
        if self.refresh_min_interval_s <= 0.0:
            self.store.ensure_views(person_id)
            return

        now_m = time.monotonic()
        last = self._last_views_refresh_monotonic.get(person_id)
        if last is None or (now_m - last) >= self.refresh_min_interval_s:
            self.store.ensure_views(person_id)
            self._last_views_refresh_monotonic[person_id] = now_m

    # ----------------- Aggregation from the KG -----------------

    def get_topic_state(self, person_id: str) -> List[SmalltalkCandidate]:
        """
        Aggregates per topic:
        - time-decayed preference score (ensure_preferences_view)
        - last episode (timestamp, season, place)
        - occurrence count (episode_count)
        """
        # Refresh views (including preferences with exponential decay)
        # PERF ONLY: optional throttling (defaults to always refresh)
        self._maybe_ensure_views(person_id)

        # --- NEW: Cache by person_version (invalidate on upsert_episode) ---
        ver = getattr(self.store, "_person_version", {}).get(person_id, 0)
        cached = self._topic_state_cache.get(person_id)
        if cached is not None and cached[0] == ver:
            rows = cached[1]
            # Rehydrate fresh objects (rank_candidates mutates final_score)
            return [
                SmalltalkCandidate(
                    topic_iri=r["topic_iri"],
                    episodic_score=r["episodic_score"],
                    last_valid_from=r["last_valid_from"],
                    last_episode_iri=r["last_episode_iri"],
                    last_season=r["last_season"],
                    last_place_qid=r["last_place_qid"],
                    episode_count=r["episode_count"],
                    cluster_id=r["cluster_id"],
                    final_score=0.0,
                    emotional_intensity=r["emotional_intensity"],
                )
                for r in rows
            ]

        # 1) Read scores from preferences view
        v_pref_iri = URIRef(f"urn:kg:view:preferences:{person_id}")
        g_pref = self.store._graph(v_pref_iri)

        scores: Dict[str, float] = {}
        P_CONF = self._P_CONF
        for t, _, o in g_pref.triples((None, P_CONF, None)):
            scores[str(t)] = float(o)

        # 2) Last episode + metadata + counts per topic
        last_info: Dict[str, Dict[str, Optional[str]]] = {}
        counts: Dict[str, int] = defaultdict(int)

        P_TOPIC = self._P_TOPIC
        P_VALID_FROM = self._P_VALID_FROM
        P_SEASON = self._P_SEASON
        P_PLACE = self._P_PLACE

        for ep, g in self.store._episodes_for_person(person_id):
            # PERF: local bind
            objects = g.objects

            topic = next(objects(ep, P_TOPIC), None)
            if not topic:
                continue

            t_str = str(topic)
            counts[t_str] += 1

            vf = next(objects(ep, P_VALID_FROM), None)
            season = next(objects(ep, P_SEASON), None)
            place = next(objects(ep, P_PLACE), None)

            ts_str = str(vf) if vf else ""
            cur = last_info.get(t_str)
            # select latest episode by timestamp
            if (cur is None) or (ts_str > cur["valid_from"]):
                place_qid = None
                if place:
                    # PERF: rsplit is slightly cheaper than split for last segment
                    place_qid = str(place).rsplit("/", 1)[-1]
                last_info[t_str] = {
                    "episode_iri": str(ep),
                    "valid_from": ts_str,
                    "season": str(season) if season else None,
                    "place_qid": place_qid,
                }

        # 3) Convert to candidate objects
        topic_label = self._topic_label
        cluster_for_topic = self._cluster_for_topic
        parse_iso = self._parse_iso

        rows: List[Dict[str, Any]] = []  # <-- FIX: rows defined

        for topic_iri, meta in last_info.items():
            ts = meta["valid_from"]
            dt = parse_iso(ts) if ts else None
            label = topic_label(topic_iri)
            intensity = TOPIC_INTENSITY.get(label, 1)

            rows.append({
                "topic_iri": topic_iri,
                "episodic_score": scores.get(topic_iri, 0.0),
                "last_valid_from": dt,
                "last_episode_iri": meta["episode_iri"],
                "last_season": meta["season"],
                "last_place_qid": meta["place_qid"],
                "episode_count": counts[topic_iri],
                "cluster_id": cluster_for_topic(topic_iri),
                "emotional_intensity": intensity,
            })

        # Cache it (base rows only)
        self._topic_state_cache[person_id] = (ver, rows)

        # Return fresh candidate objects
        return [
            SmalltalkCandidate(
                topic_iri=r["topic_iri"],
                episodic_score=r["episodic_score"],
                last_valid_from=r["last_valid_from"],
                last_episode_iri=r["last_episode_iri"],
                last_season=r["last_season"],
                last_place_qid=r["last_place_qid"],
                episode_count=r["episode_count"],
                cluster_id=r["cluster_id"],
                final_score=0.0,
                emotional_intensity=r["emotional_intensity"],
            )
            for r in rows
        ]

    # ----------------- Scoring components -----------------

    def _sim_context(self, cand: SmalltalkCandidate, ctx: SmalltalkContext) -> float:
        """
        Context similarity:
        - Topic match: +1.0
        - Season match: +0.5
        - Place match: +0.5
        (very simple heuristic, extendable later)
        """
        sim = 0.0

        # Topic match (e.g. last turn was about weather)
        if ctx.current_topic_iri and cand.topic_iri == ctx.current_topic_iri:
            sim += 1.0

        # Season match
        if ctx.season and cand.last_season and cand.last_season == ctx.season:
            sim += 0.5

        # Place match (e.g., place-memory to Q1799)
        if ctx.place_qid and cand.last_place_qid and cand.last_place_qid == ctx.place_qid:
            sim += 0.5

        return sim

    def _novelty(self, cand: SmalltalkCandidate, ctx: SmalltalkContext) -> float:
        """
        Novelty bonus:
        - +1.0 if topic has not been used in this session
        - -0.5 if it has already been used
        """
        if not ctx.recent_topics_session:
            return 0.0
        if cand.topic_iri not in ctx.recent_topics_session:
            return 1.0   # completely new
        return -0.5      # already used in this session

    def _redundancy(self, cand: SmalltalkCandidate, ctx: SmalltalkContext) -> float:
        """
        Redundancy penalty:
        - the more often the topic appears in the current session,
          the stronger the negative influence
        """
        if not ctx.recent_topics_session:
            return 0.0
        count = ctx.recent_topics_session.count(cand.topic_iri)
        return float(count)

    def _allow_self_disclosure(self, ctx: SmalltalkContext) -> bool:
        """
        Decide whether we may add a short self-disclosing snippet
        in this session (LISSA-style: at most once per session,
        and not in the very first session).

        Aktuell deaktiviert: es wird NIE self-disclosed.
        """
        # Temporarily disabled: no self-disclosure during evaluation.
        return False

        # --- Original LISSA-Logik (für späteres Reaktivieren) ---
        # if ctx.session_index is None or ctx.session_index <= 1:
        #     return False
        # if ctx.session_id is None:
        #     return False
        #
        # # Only once per session
        # if ctx.session_id in self._self_disclosure_sessions:
        #     return False
        #
        # # Mark as used and allow
        # self._self_disclosure_sessions.add(ctx.session_id)
        # return True

    # ----------------- Global ranking -----------------

    def rank_candidates(
        self,
        candidates: List[SmalltalkCandidate],
        ctx: SmalltalkContext,
        lambdas: Tuple[float, float, float, float] = (1.0, 0.7, 0.4, 0.4),
    ) -> List[SmalltalkCandidate]:
        """
        final(c) = λ1 * episodic_score
                 + λ2 * sim_context
                 + λ3 * novelty
                 - λ4 * redundancy

        Ursprünglich LISSA-inspired:
        - topics with emotional_intensity above the allowed band for the current
          session_index are penalised
        - BUT: if the candidate corresponds to the *current* user topic
          (ctx.current_topic_iri), the penalty is softened.

        >>> Für die aktuelle Evaluation ist dieses Intensitäts-Gating deaktiviert.
        """
        λ1, λ2, λ3, λ4 = lambdas
        max_intensity = self._max_intensity_for_session(ctx.session_index)

        for c in candidates:
            s_epi = c.episodic_score
            s_ctx = self._sim_context(c, ctx)
            s_nov = self._novelty(c, ctx)
            s_red = self._redundancy(c, ctx)

            base_score = λ1 * s_epi + λ2 * s_ctx + λ3 * s_nov - λ4 * s_red

            # Aktuell: kein emotional_intensity-Penalty, nur Basis-Score.
            c.final_score = base_score

            # --- Original LISSA-Intensitäts-Gating (temporär deaktiviert) ---
            # # Is this the topic the user is currently talking about?
            # is_current_topic = (
            #     ctx.current_topic_iri is not None
            #     and c.topic_iri == ctx.current_topic_iri
            # )
            #
            # if c.emotional_intensity > max_intensity:
            #     # Default LISSA penalty for "too hard" topics
            #     penalty_factor = 1.5
            #
            #     # LISSA-style off-track handling:
            #     # if the user is *currently* talking about this harder topic,
            #     # we soften the penalty so that a short subdialogue can happen
            #     # before steering back to safer topics.
            #     if is_current_topic:
            #         penalty_factor = 0.5
            #
            #     penalty = penalty_factor * (c.emotional_intensity - max_intensity)
            #     c.final_score = base_score - penalty
            # else:
            #     c.final_score = base_score

        return sorted(candidates, key=lambda x: x.final_score, reverse=True)

    # ----------------- Diversity / serendipity -----------------

    def pick_diverse_top_k(
        self,
        ranked: List[SmalltalkCandidate],
        k: int,
        max_per_cluster: int = 1,
    ) -> List[SmalltalkCandidate]:
        """
        Pick at most k candidates from a sorted list,
        but no more than max_per_cluster per cluster_id.
        """
        chosen: List[SmalltalkCandidate] = []
        per_cluster: Dict[str, int] = {}

        for c in ranked:
            cl = c.cluster_id or "other"
            if per_cluster.get(cl, 0) >= max_per_cluster:
                continue
            chosen.append(c)
            per_cluster[cl] = per_cluster.get(cl, 0) + 1
            if len(chosen) >= k:
                break
        return chosen

    # ----------------- Openers / responses -----------------

    def make_openers(
        self,
        cands: List[SmalltalkCandidate],
        include_self_disclosure: bool = False,
    ) -> List[str]:
        """
        Generate simple, gerontology-friendly small talk openers.
        Optional self-disclosure ist aktuell deaktiviert.
        """
        openers: List[str] = []
        self_disclosures_used = 0

        for c in cands:
            label = self._topic_label(c.topic_iri)

            if label == "weather":
                opener = "How is the weather today where you are – more pleasant or rather exhausting for you?"
            elif label == "activity":
                opener = "Have you been able to do something nice recently or go outside a little?"
            elif label == "hobby":
                opener = "Have you had a chance to spend some time on your hobbies recently?"
            elif label == "place-memory":
                opener = "Is there a place from your life that you like to think back to at the moment?"
            elif label == "sleep":
                opener = "How have you been sleeping over the last nights – more restful or rather restless?"
            elif label == "health-light":
                opener = "How does your body feel at the moment – mostly okay or is there something that bothers you?"
            elif label == "mobility":
                opener = "Have you been able to go for a walk or move around a bit in a way that feels right for you?"
            elif label == "social-contact":
                opener = "Have you had any visits or nice conversations with someone lately?"
            elif label == "daily-routine":
                opener = "What does a good day look like for you – what kinds of things feel good in your everyday life?"
            else:
                opener = "What would you like to talk about a little right now?"

            # Optional: at most 1 self-disclosure per call, and only for easy/medium topics
            # (LISSA) – aktuell vollständig deaktiviert.
            #
            # if include_self_disclosure and self_disclosures_used == 0:
            #     snippet = SELF_DISCLOSURE_SNIPPETS.get(label)
            #     if snippet and c.emotional_intensity <= 2:
            #         opener = f"{opener} {snippet}"
            #         self_disclosures_used += 1

            openers.append(opener)
        return openers

    def suggest_openers(
        self,
        ctx: SmalltalkContext,
        k: int = 3,
        enable_self_disclosure: bool = False,
    ) -> Dict[str, object]:
        """
        End-to-end pipeline:
        - fetch topic state from the KG
        - rank with context
        - apply diversity/serendipity
        - generate smalltalk openers
        - return debug info for explainability

        Self-Disclosure (LISSA) ist über _allow_self_disclosure()
        aktuell immer deaktiviert.
        """
        candidates = self.get_topic_state(ctx.person_id)
        ranked = self.rank_candidates(candidates, ctx)
        picked = self.pick_diverse_top_k(ranked, k=k)

        include_sd = enable_self_disclosure and self._allow_self_disclosure(ctx)
        openers = self.make_openers(picked, include_self_disclosure=include_sd)

        debug = [
            {
                "topic": c.topic_iri,
                "final_score": c.final_score,
                "episodic_score": c.episodic_score,
                "episode_count": c.episode_count,
                "last_valid_from": c.last_valid_from.isoformat() if c.last_valid_from else None,
                "last_episode": c.last_episode_iri,
                "last_season": c.last_season,
                "last_place_qid": c.last_place_qid,
                "cluster_id": c.cluster_id,
                "emotional_intensity": c.emotional_intensity,
            }
            for c in picked
        ]

        return {
            "person": ctx.person_id,
            "openers": openers,
            "self_disclosure_used": include_sd,
            "candidates": debug,
        }

    # ----------------- JSON snapshot for LLM -----------------

    def build_kg_snapshot(
        self,
        ctx: SmalltalkContext,
        k: int = 5,
        lambdas: Tuple[float, float, float, float] = (1.0, 0.7, 0.4, 0.4),
    ) -> Dict[str, object]:
        """
        Build a compact JSON with the most relevant facts for the LLM:

        - context (topic/season/place/session topics/index)
        - top-k candidates incl. scores and last episode
        """
        candidates = self.get_topic_state(ctx.person_id)
        ranked = self.rank_candidates(candidates, ctx, lambdas=lambdas)
        picked = self.pick_diverse_top_k(ranked, k=k)

        topics_json = []
        for c in picked:
            topics_json.append(
                {
                    "topic_iri": c.topic_iri,
                    "cluster_id": c.cluster_id,
                    "emotional_intensity": c.emotional_intensity,
                    "episodic_score": c.episodic_score,
                    "final_score": c.final_score,
                    "episode_count": c.episode_count,
                    "last_valid_from": c.last_valid_from.isoformat() if c.last_valid_from else None,
                    "last_episode_iri": c.last_episode_iri,
                    "last_season": c.last_season,
                    "last_place_qid": c.last_place_qid,
                }
            )

        return {
            "now": datetime.now(timezone.utc).isoformat(),
            "person": ctx.person_id,
            "context": {
                "current_topic_iri": ctx.current_topic_iri,
                "season": ctx.season,
                "place_qid": ctx.place_qid,
                "recent_topics_session": ctx.recent_topics_session or [],
                "session_index": ctx.session_index,
            },
            "topics": topics_json,
        }


__all__ = [
    "SmalltalkContext",
    "SmalltalkCandidate",
    "SmalltalkEngine",
]
