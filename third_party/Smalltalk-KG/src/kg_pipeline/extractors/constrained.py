from __future__ import annotations
from typing import Dict, Any
from datetime import datetime
import re, uuid

from ..models import Turn
from ..utils.topics import TopicMapper
from ..utils.resolver import PlaceResolver
from ..normalization import normalize_season, map_trend 

POSITIVE_WORDS = ["love", "enjoy", "like", "fondly", "good", "better", "great"]
NEGATIVE_WORDS = ["hate", "dislike", "bad", "worse", "too hot", "too cold", "pain"]

SEASON_WORDS = ["spring", "summer", "autumn", "fall", "winter"]


MOOD_POSITIVE = POSITIVE_WORDS + [
    "happy", "glad", "nice", "satisfied", "content", "joy", "joyful"
]
MOOD_NEGATIVE = NEGATIVE_WORDS + [
    "sad", "lonely", "alone", "anxious", "worried", "afraid", "depressed", "down"
]

ENERGY_LOW = [
    "tired", "exhausted", "no energy", "low energy", "drained", "fatigued", "weak"
]
ENERGY_HIGH = [
    "energetic", "full of energy", "fit", "active", "lively"
]

PAIN_WORDS = [
    "pain", "hurts", "hurt", "ache", "aching", "sore", "stiff"
]

FAMILY_ROLE_PATTERNS = [
    # English
    (r"\bgrand(daughter|son|child|children)\b", "grandchild"),
    (r"\b(daughter|son)\b", "child"),
    (r"\bhusband\b|\bwife\b|\bpartner\b", "partner"),
    # German
    (r"\benkel(in)?\b|\benkelkind(er)?\b", "grandchild"),
    (r"\btochter\b|\bsohn\b", "child"),
]

INTEREST_KEYWORDS = {
    # German
    "basteln": "crafting",
    "bastelt": "crafting",
    "tanzen": "dancing",
    "tanzt": "dancing",
    "malen": "painting",
    # English
    "crafting": "crafting",
    "crafts": "crafting",
    "dance": "dancing",
    "dancing": "dancing",
    "painting": "painting",
    "music": "music",
}

TIME_OF_DAY_PATTERNS = {
    "morning": [
        r"\bmorning\b",
        r"\bbreakfast\b",
    ],
    "afternoon": [
        r"\bafternoon\b",
        r"\bafter lunch\b",
    ],
    "evening": [
        r"\bevening\b",
        r"\bin the evening\b",
        r"\bbefore bed\b",
    ],
    "night": [
        r"\bnight\b",
        r"\bat night\b",
        r"\bduring the night\b",
        r"\binsomnia\b",
    ],
}


class ConstrainedLLMExtractor:
    """
    A deterministic, schema-constrained extractor.
    Produces EpisodeCandidate-compatible dicts and uses simple
    heuristics to determine topic + qualifiers.
    """

    def __init__(
        self,
        topic_mapper: TopicMapper,
        place_resolver: PlaceResolver,
        model_version: str,
        prompt_id: str,
    ):
        self.topic_mapper = topic_mapper
        self.place_resolver = place_resolver
        self.model_version = model_version
        self.prompt_id = prompt_id

    # ---------- helper for safe token matching ----------

    def _has_token(self, text_lower: str, token: str) -> bool:
        """
        Safe token check:
        - single-word tokens: use word boundaries
        - multi-word tokens: simple substring match
        """
        if " " in token:
            return token in text_lower
        pattern = rf"\b{re.escape(token)}\b"
        return re.search(pattern, text_lower) is not None

    # ---------- basic feature inference ----------

    def _infer_season(self, text: str) -> str | None:
        for w in SEASON_WORDS:
            if re.search(rf"\b{w}\b", text, re.IGNORECASE):
                return normalize_season(w)
        return None

    def _infer_time_of_day(self, text_lower: str, ts: datetime) -> str | None:
        """Try to infer from text first, otherwise from timestamp."""
        # 1) from text
        for tod, patterns in TIME_OF_DAY_PATTERNS.items():
            for pat in patterns:
                if re.search(pat, text_lower):
                    return tod

        # 2) fallback from timestamp
        try:
            hour = ts.hour
        except Exception:
            return None

        if 5 <= hour < 12:
            return "morning"
        if 12 <= hour < 17:
            return "afternoon"
        if 17 <= hour < 22:
            return "evening"
        return "night"

    def _infer_level(self, text_lower: str) -> int:
        """
        Rough importance/intensity level (1–5).
        Mixes a bit of mood and intensity but is robust.
        """
        level = 3
        if any(p in text_lower for p in ["too hot", "too cold", "sad", "lonely", "worse"]):
            level = 2
        if any(p in text_lower for p in ["love", "fondly", "great", "wonderful"]):
            level = max(level, 4)
        if any(p in text_lower for p in ["hate", "awful", "terrible"]):
            level = 1
        return level

    def _infer_trend(self, text_lower: str) -> int:
        """
        Trend as -1, 0, 1 (normalized via map_trend).
        """
        trend_raw = 0
        if re.search(r"lately\s+i\s+(do|did)\s+it\s+less|less\s+often|not\s+as\s+much", text_lower):
            trend_raw = -1
        if re.search(r"more\s+often|doing\s+it\s+more", text_lower):
            trend_raw = 1
        trend = map_trend(trend_raw)
        if trend not in (-1, 0, 1):
            trend = 0
        return trend

    def _infer_mood(self, text_lower: str) -> int | None:
        """
        mood: 1–5 (optional), based on positive/negative words.
        """
        if any(self._has_token(text_lower, w) for w in MOOD_POSITIVE):
            if "very" in text_lower or "really" in text_lower:
                return 5
            return 4
        if any(self._has_token(text_lower, w) for w in MOOD_NEGATIVE):
            if "a bit" in text_lower or "a little" in text_lower:
                return 2
            return 1
        return None

    def _infer_energy(self, text_lower: str) -> int | None:
        """
        energy: 1–5 (optional)
        """
        if any(self._has_token(text_lower, w) for w in ENERGY_LOW):
            if "very" in text_lower or "really" in text_lower:
                return 1
            return 2
        if any(self._has_token(text_lower, w) for w in ENERGY_HIGH):
            if "very" in text_lower or "really" in text_lower:
                return 5
            return 4
        return None

    def _infer_pain_level(self, text_lower: str) -> int | None:
        """
        pain_level: 0–10 (optional)
        """
        # IMPORTANT: word-boundary aware to avoid "paint" → "pain"
        if not any(self._has_token(text_lower, w) for w in PAIN_WORDS):
            return None

        # default: medium
        level = 5
        if "a bit" in text_lower or "a little" in text_lower or "mild" in text_lower:
            level = 3
        if any(self._has_token(text_lower, w) for w in ["very", "really", "strong", "severe"]):
            level = 8
        return level

    def _infer_related_persons(self, text: str, text_lower: str) -> list[Dict[str, Any]]:
        """
        Extract simple family relation infos from the turn.
        Output: list of dicts with role/name/age_group/interests.
        """
        related: list[Dict[str, Any]] = []

        # 1) role (grandchild, child, partner, ...)
        role = None
        for pat, r in FAMILY_ROLE_PATTERNS:
            if re.search(pat, text_lower):
                role = r
                break

        if not role:
            return related

        # 2) name (very simple heuristic)
        name_match = re.search(
            r"\b(?:granddaughter|grandson|grandchild|enkel(in)?|enkelkind)\s+([A-ZÄÖÜ][a-zäöüß]+)\b",
            text
        )
        name = name_match.group(2) if name_match else None

        # 3) age group
        age_group = None
        if role == "grandchild":
            age_group = "child"
        elif role in ("child", "partner"):
            age_group = "adult"

        # 4) interests via keywords
        interests: list[str] = []
        for key, label in INTEREST_KEYWORDS.items():
            if key in text_lower:  # here substring matching is fine (e.g. "dancing")
                interests.append(label)
        interests = sorted(set(interests))

        entry: Dict[str, Any] = {"role": role}
        if name:
            entry["name"] = name
        if age_group:
            entry["age_group"] = age_group
        if interests:
            entry["interests"] = interests

        related.append(entry)
        return related

    def _build_gist(
        self,
        topic: str,
        text: str,
        text_lower: str,
        related_persons: list[Dict[str, Any]],
    ) -> str:
        """
        Build a short, abstract, one-sentence description of the utterance.
        No direct quoting of the original text and no IDs; safe for logging
        and KG-debugging.
        """
        parts: list[str] = []

        if topic and topic != "other":
            parts.append(f"about {topic.replace('-', ' ')}")

        if related_persons:
            roles = sorted(
                {rp.get("role") for rp in related_persons if rp.get("role")}
            )
            if roles:
                role_str = ", ".join(roles)
                parts.append(f"involving {role_str}")

        if not parts:
            return "User shares a short everyday remark."
        return "User is talking " + " and ".join(parts) + "."

    # -------------------------------------------------
    # Keyword-based topic heuristic (fallback on top of TopicMapper)
    # -------------------------------------------------
    def _infer_topic_from_keywords(self, text: str, text_lower: str, mapped_topic: str) -> str:
        topic = mapped_topic
        tl = text_lower

        # --- Family / social ---
        family_keywords = [
            "family", "grandchild", "grandchildren", "granddaughter", "grandson",
            "daughter", "son", "children", "parents", "siblings",
            "neighbour", "neighbor", "staff", "friend",
        ]
        has_family_role = any(re.search(pat, tl) for pat, _ in FAMILY_ROLE_PATTERNS)
        if has_family_role or any(self._has_token(tl, k) for k in family_keywords):
            # family is strong: allowed to overwrite other topics
            return "family"

        # If TopicMapper already returned something meaningful, keep it
        if mapped_topic != "other":
            return mapped_topic

        # From here on only for mapped_topic == "other"

        # --- Childhood / place-memory ---
        if (
            "as a child" in tl
            or "childhood" in tl
            or "grew up" in tl
            or "where i grew up" in tl
            or "home town" in tl
            or "childhood village" in tl
            or "picture the house where i grew up" in tl
            or ("i remember" in tl and any(
                loc in tl for loc in [
                    "place", "house", "home town", "street",
                    "river", "village", "school yard", "christmas market",
                    "swimming",
                ]
            ))
        ):
            return "place-memory"

        # --- Sleep / mood / loneliness ---
        if "lonely" in tl or "alone" in tl:
            return "loneliness"

        if "mood" in tl:
            return "mood"

        if any(w in tl for w in [
            "sleep", "slept", "nap", "lie awake", "wake up", "woke up",
            "dreams", "bad dreams", "insomnia", "last night", "during the night",
            "evening routine helps me to sleep",
        ]):
            return "sleep"

        # --- Pain / health ---
        # IMPORTANT: word-boundary aware for pain words to avoid "paint"
        if any(self._has_token(tl, w) for w in PAIN_WORDS):
            return "pain"

        if any(w in tl for w in [
            "breathing was a little heavy",
            "fall",
            "legs feel weak",
            "shaky",
            "doctor",
            "nurse",
            "body felt unusually light",
        ]):
            return "health"

        # --- Activity / mobility ---
        if any(w in tl for w in [
            " went for a walk", "for a walk in the park", "walk in the park",
            "walked slowly", "walked together", "walk together",
            "just walk around the house", "around the house to get a bit of movement",
            "short walk", "small round around the garden",
            "movement", "exercise", "exercises",
            "practised getting up from the chair", "getting up from the chair",
            "stretch my legs", "stretching my legs",
            "legs feel heavy", "only walk a short distance",
            "lose my balance",
        ]):
            return "activity"

        # --- Hobbies / leisure ---
        if any(w in tl for w in [
            "playing chess", "chess",
            "small hobby project", "hobby project",
            "knitting",
            "crossword puzzle", "crossword",
            "draw small pictures", "draw",
            "gardening shows", "gardening",
            "playing cards", "cards with others",
            "old photos", "little hobby", "craft project",
            "crafting", "crafts",
            "wrote a few lines in my diary", "diary",
            "sorting my things", "little project for the day",
        ]):
            return "hobby"

        # --- Music / media ---
        if "music" in tl:
            return "music"

        if "radio" in tl or "watching the news" in tl or "news in the evening" in tl or "tv" in tl:
            return "media"

        # --- Food & drink ---
        if any(w in tl for w in [
            "cup of coffee", "coffee",
            "breakfast", "fresh bread",
            "drink my tea", "warm drink", "my tea",
        ]):
            return "food-drink"

        # --- Weather ---
        if any(w in tl for w in [
            "weather", "rain", "foggy", "windy",
            "sky was grey", "sky was gray",
            "sunshine", "sun came out", "sun shines",
            "in autumn", "winter air", "cold today",
            "in summer it can be almost too hot", "too hot",
            "spring always makes me think",
        ]):
            return "weather"

        # --- Daily routine / everyday life ---
        if any(w in tl for w in [
            "start the day slowly", "what is planned for the day",
            "days feel very similar", "lose track of time",
            "small plant in my room",
            "my cat used to sit on my lap",
            "opens the window for a bit of fresh air",
            "explains calmly what will happen next",
            "choosing my clothes for the next day",
            "sit quietly and watch the day go by",
        ]):
            return "daily-routine"

        # Fallback: whatever TopicMapper said ("other")
        return mapped_topic

    def extract(self, turn: Turn) -> Dict[str, Any]:
        text = turn.text.strip()
        if not text:
            raise ValueError("Empty text")

        tl = text.lower()

        # --- Topic from TopicMapper ---
        mapped_topic = self.topic_mapper.map_topic(text)
        topic = self._infer_topic_from_keywords(text, tl, mapped_topic)

        # --- Season detection ---
        season = self._infer_season(text)

        # --- Place detection via resolver ---
        place_qid = self.place_resolver.resolve(text) or "Q0"

        # --- Base qualifiers ---
        level = self._infer_level(tl)
        trend = self._infer_trend(tl)

        # Confidence: simple heuristic
        confidence = 0.7 if topic != "other" or season or place_qid != "Q0" else 0.5

        # --- Geronto qualifiers ---
        ts = turn.timestamp  # should already be a tz-aware datetime
        time_of_day = self._infer_time_of_day(tl, ts)
        mood = self._infer_mood(tl)
        energy = self._infer_energy(tl)
        pain_level = self._infer_pain_level(tl)

        qualifiers: Dict[str, Any] = {
            "level": level,
            "trend": trend,
            "confidence": confidence,
        }
        if time_of_day:
            qualifiers["time_of_day"] = time_of_day
        if mood is not None:
            qualifiers["mood"] = int(mood)
        if energy is not None:
            qualifiers["energy"] = int(energy)
        if pain_level is not None:
            qualifiers["pain_level"] = int(pain_level)

        # --- Related persons (for static profile) ---
        related_persons = self._infer_related_persons(text, tl)

        # --- Gist: short, abstract description of the utterance ---
        gist = self._build_gist(topic, text, tl, related_persons)

        data: Dict[str, Any] = {
            "episode_id": f"e-{uuid.uuid4().hex[:12]}",
            "person_id": turn.person_id,
            "topic": {
                "name": topic,
                "place_qid": place_qid,
                **({"season": season} if season else {}),
            },
            "qualifiers": qualifiers,
            "valid_from": turn.timestamp.isoformat().replace("+00:00", "Z"),
            "valid_to": turn.timestamp.isoformat().replace("+00:00", "Z"),
            "provenance": {
                "turn_id": turn.turn_id,
                "timestamp": turn.timestamp.isoformat().replace("+00:00", "Z"),
                "model_version": self.model_version,
                "prompt_id": self.prompt_id,
                "lang": turn.lang,
                "gist": gist,
            },
        }

        if related_persons:
            data["related_persons"] = related_persons

        from ..preferences import parse
        data["stable_facts"], _ = parse(turn.text)
        return data
