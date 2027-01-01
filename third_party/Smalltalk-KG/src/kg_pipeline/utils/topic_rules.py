from __future__ import annotations
from typing import Optional
import re


def _has_any(text_lower: str, keywords: list[str]) -> bool:
    """
    Helper: checks whether any keyword appears in the text.
    - single-word keywords: word-boundary match (\\bword\\b)
    - multi-word keywords: simple substring match
    """
    for kw in keywords:
        if " " in kw:
            if kw in text_lower:
                return True
        else:
            pattern = rf"\b{re.escape(kw)}\b"
            if re.search(pattern, text_lower):
                return True
    return False


def infer_topic_from_keywords(text: str, mapped_topic: str = "other") -> str:
    """
    Heuristic topic assignment based on keywords.
    - mapped_topic: result of the basic TopicMapper (e.g. from topics.json / embeddings)
    - returns: final topic name (e.g. "family", "weather", "hobby", ...)
    """

    tl = text.lower()
    topic = (mapped_topic or "other").strip() or "other"

    # -------------------------------------------------
    # 1) FAMILY / SOCIAL (strong category, may overwrite everything)
    # -------------------------------------------------
    family_role_patterns = [
        r"\bgrand(daughter|son|child|children)\b",
        r"\bgrandchildren\b",
        r"\bdaughter\b",
        r"\bson\b",
        r"\bparents?\b",
        r"\bsiblings?\b",
        r"\bfamily\b",
        r"\bchildren\b",
    ]
    family_keywords = [
        "granddaughter",
        "grandson",
        "grandchildren",
        "my family",
        "my daughter",
        "my son",
        "my parents",
        "my siblings",
        "my children",
        "friend from the past",
        "neighbour",
        "neighbor",
        "staff",
    ]

    # Sätze, die eher nach „Wohn-Erinnerung“ klingen
    home_guard_markers = [
        "we used to live",
        "house where we lived",
        "little house where we lived",
        "flat where we lived",
        "apartment where we lived",
        "the street where we lived",
    ]

    has_family = any(re.search(pat, tl) for pat in family_role_patterns) or _has_any(tl, family_keywords)
    has_homeish = _has_any(tl, home_guard_markers)

    # Nur als reines "family" taggen, wenn es nicht stark nach Wohn-Erinnerung klingt
    if has_family and not has_homeish:
        return "family"

    # -------------------------------------------------
    # 2) CHILDHOOD / PLACE-MEMORY
    # -------------------------------------------------
    home_memory_markers = [
        "we used to live",
        "used to live in a small flat",
        "our old apartment",
        "our old flat",
        "our old house",
        "the house we lived in",
        "house where we lived",
        "little house where we lived",
        "the flat we lived in",
        "the apartment we lived in",
        "the street where we lived",
        "first apartment",
        "first flat",
        "first little flat",
        "tiny flat we had back then",
        "moved to a new flat",
        "moved to another apartment",
    ]
    if _has_any(tl, home_memory_markers):
        return "home-memory"

    # -------------------------------------------------
    # 3) CHILDHOOD / PLACE-MEMORY
    #     -> z.B.:
    #        - "I often think about the street where I grew up."
    #        - "As a child I loved playing outside in our village."
    # -------------------------------------------------
    place_markers = [
        "as a child",
        "when i was a child",
        "where i grew up",
        "childhood",
        "i remember",
        "as children",
        "as a kid",
        "picture the house where i grew up",
        "the place where i grew up",
        "my hometown",
        "my home town",
    ]
    if _has_any(tl, place_markers):
        return "place-memory"
    # 2c) WORK-HISTORY 
    # -------------------------------------------------
    work_history_markers = [
        "i used to work as",
        "i used to work in",
        "i worked as",
        "i worked in",
        "my job was",
        "in my job",
        "when i was working",
        "during my working life",
        "in my working life",
        "my career",
        "as a nurse",
        "as a teacher",
        "as a driver",
        "as a secretary",
        "at the factory",
        "in the factory",
        "factory job",
        "at the office",
        "in the office",
        "office job",
        "many years in an office",
        "worked many years in an office",
        "had a lot of colleagues",
        "many colleagues at work",
        
    ]

  
    if _has_any(tl, work_history_markers) or re.search(r"\bworked\b.*\boffice\b", tl):
        return "work-history"


    # -------------------------------------------------
    # 3) SLEEP / DREAMS
    # -------------------------------------------------
    sleep_markers = [
        "last night",
        "sleep",
        "slept",
        "nap",
        "insomnia",
        "lie awake at night",
        "during the night",
        "bad dreams",
        "dreams sometimes disturb my sleep",
        "evening routine",
    ]
    if _has_any(tl, sleep_markers):
        return "sleep"

    # -------------------------------------------------
    # 4) LONELINESS
    # -------------------------------------------------
    loneliness_markers = [
        "lonely",
        "alone",
        "feel alone",
        "feel so alone",
    ]
    if _has_any(tl, loneliness_markers):
        return "loneliness"

    # -------------------------------------------------
    # 5) MOOD
    # -------------------------------------------------
    mood_markers = [
        "mood",
        "felt in a surprisingly good mood",
        "feel in a good mood",
        "felt a bit low",
        "feel a bit low",
        "my mood is often",
        "it made me feel a little tired",
    ]
    if _has_any(tl, mood_markers):
        return "mood"

    # -------------------------------------------------
    # 6) PAIN
    # -------------------------------------------------
    pain_markers = [
        "pain",
        "hurts",
        "hurt",
        "ache",
        "aching",
        "sore",
        "stiff",
        "almost without pain",
        "no pain",
    ]
    if _has_any(tl, pain_markers):
        return "pain"

    # -------------------------------------------------
    # 7) HEALTH (without explicit "pain")
    # -------------------------------------------------
    health_markers = [
        "breathing was a little heavy",
        "doctor said",
        "nurse",
        "careful not to fall",
        "legs feel weak",
        "shaky",
        "my hip felt a bit stiff",
        "my body felt unusually light",
        "worry sometimes that the pain will get worse in the future",
    ]
    if _has_any(tl, health_markers):
        return "health"

    # -------------------------------------------------
    # 8) ACTIVITY / MOBILITY
    # -------------------------------------------------
    activity_markers = [
        "went for a walk",
        "for a walk",
        "walk around the house",
        "walked slowly",
        "walk every day",
        "walk up the stairs",
        "short walk",
        "small round around the garden",
        "short distance",
        "practised getting up from the chair",
        "feel safer walking",
        "few simple exercises",
        "to move and look outside",
        "stand at the window for a while",
        "getting up from the chair",
        "i walked together with another resident",
    ]
    if _has_any(tl, activity_markers):
        return "activity"

    # -------------------------------------------------
    # 9) MUSIC
    # -------------------------------------------------
    if _has_any(tl, ["music"]):
        return "music"

    # -------------------------------------------------
    # 10) HOBBIES
    # -------------------------------------------------
    hobby_markers = [
        "playing chess",
        "read a book",
        "small hobby project",
        "knitting",
        "crossword",
        "draw small pictures",
        "gardening shows on tv",
        "playing cards with others",
        "old photos as a little hobby",
        "small craft project",
        "craft project",
        "lines in my diary",
        "sorting my things",
        "little project for the day",
        "did some crafting together",
        "crafting together",
    ]
    if _has_any(tl, hobby_markers):
        return "hobby"

    # -------------------------------------------------
    # 11) MEDIA
    # -------------------------------------------------
    media_markers = [
        "listening to the radio",
        "watching the news",
        "on tv",
        "news in the evening",
        "radio while i drink my tea",
    ]
    if _has_any(tl, media_markers):
        return "media"

    # -------------------------------------------------
    # 12) FOOD / DRINK
    # -------------------------------------------------
    food_markers = [
        "cup of coffee",
        "coffee",
        "tea",
        "breakfast",
        "bread",
        "eat",
        "food",
        "lunch",
        "dinner",
        "meal",
    ]
    if _has_any(tl, food_markers):
        return "food-drink"

    # -------------------------------------------------
    # 13) WEATHER
    # -------------------------------------------------
    weather_markers = [
        "weather",
        "rain",
        "rainy",
        "foggy",
        "fog",
        "windy",
        "sun came out",
        "sunshine",
        "sky was grey",
        "cold today",
        "winter air",
        "in autumn",
        "in summer",
        "spring always makes me think of fresh air",
        "fresh air and new flowers",
    ]
    if _has_any(tl, weather_markers):
        return "weather"

    # -------------------------------------------------
    # 14) DAILY ROUTINE / OTHER EVERYDAY
    # -------------------------------------------------
    daily_markers = [
        "start the day slowly",
        "planned for the day",
        "days feel very similar",
        "lose track of time",
        "small plant in my room",
        "looking after the small plant",
        "my cat used to sit on my lap",
        "opens the window for a bit of fresh air",
        "explains calmly what will happen next",
        "choosing my clothes for the next day",
        "sit quietly and watch the day go by",
    ]
    if _has_any(tl, daily_markers):
        return "daily-routine"

    # -------------------------------------------------
    # Nothing matched: fallback = mapped topic
    # -------------------------------------------------
    return topic
