import re, sys, os
import unicodedata
from .model import HISTORY_SIZE
from pathlib import Path
from datetime import datetime, timedelta
from calendar import day_name
from functools import lru_cache


@lru_cache
def base():
    repo = (
        Path(os.environ.get("AELOS_ROOT", Path(__file__).resolve().parents[2]))
        / "third_party/Smalltalk-KG"
    )
    sys.path.insert(0, str(repo))
    from src.kg_pipeline import preferences

    return preferences


def norm(s):
    return " ".join(s.casefold().split()).strip(" .!。！")


def time_of(text, ts):
    dt = datetime.fromisoformat(ts).date()

    def days(n):
        return (dt - timedelta(days=n)).isoformat()

    lower = text.lower()
    for word, n in [
        ("yesterday", 1),
        ("昨天", 1),
        ("前天", 2),
        ("today", 0),
        ("今天", 0),
    ]:
        if word in lower:
            return word, days(n)
    for i, day in enumerate(day_name):
        if "last " + day.lower() in lower:
            return "last " + day, days((dt.weekday() - i) % 7 or 7)
    for word in ("上个月", "last month", "上月"):
        if word in lower:
            return word, (dt.replace(day=1) - timedelta(days=1)).strftime("%Y-%m")
    for word in ("去年", "last year"):
        if word in lower:
            return word, str(dt.year - 1)
    m = re.search(r"\b\d{4}-\d\d-\d\d\b", text)
    if m:
        try:
            return m[0], datetime.fromisoformat(m[0]).date().isoformat()
        except ValueError:
            pass
    m = re.search(
        r"\b(?:(?:in )?(?:January|February|March|April|May|June|July|August|September|October|November|December)(?: \d{4})?|(?:in )?\d{4}|(?:\d+|one|two|three|four|five|a few) (?:day|week|month|year)s? ago|(?:last|next) (?:summer|winter|spring|fall|weekend|week|month|year)|recently|(?:every|each) (?:day|week)|daily|weekly)\b|最近|上周",
        text,
        re.I,
    )
    if m and m[0].lower() == "may" and m[0] != "May":
        return "", ""
    return (m[0] if m else ""), ""


def record(t, kind, subject, relation, value, quote, **kw):
    return dict(
        source=t["dia_id"],
        kind=kind,
        subject=subject,
        relation=relation,
        value=value,
        quote=quote,
        negative=False,
        participants=[],
        location="",
        time_text=kw.pop("time_text", ""),
        **kw,
    )


EVENT = r"went|visited|ran|painted|drank|ate|met|joined|attended|bought|moved|adopted|finished|started|took|played|got|made|saw|traveled|travelled|won|read|wrote|graduated|hiked|cooked|helped|signed up|participated|worked|had|spent|did|去了|喝了|参加了|到访了"


def rules(t, history):
    speaker = t["speaker_id"]
    out = []
    for raw in re.split(r"(?<=[.!?。！？])\s*", t["text"]):
        s = raw.strip(" 。.!！")
        if not s or s.endswith(("?", "？", "吗")):
            continue
        reported = re.fullmatch(
            r"(?:我听说|据说|(?:[A-Za-z]+ )?说)?([A-Z][a-z]+)\s*(?:说她|说他)?(不再喜欢|不喜欢|喜欢)(.+)",
            s,
        )
        who = speaker
        claim = s
        if reported:
            who = reported[1]
            claim = "我" + reported[2] + reported[3]
        elif m := re.fullmatch(
            r"([A-Z][a-z]+) (likes|does not like|no longer likes) (.+)", s
        ):
            who = m[1]
            claim = "I " + ("like" if m[2] == "likes" else "do not like") + " " + m[3]
        elif re.fullmatch(r"(?:我也喜欢|我也喜欢它|I like it too)", s, re.I):
            if history:
                prior, _ = base().parse(history[-1]["text"])
                if len(prior) == 1:
                    claim = "I like " + prior[0]["label"]
        prefs, _ = base().parse(claim)
        if prefs:
            for p in prefs:
                r = record(t, "fact", who, "likes", p["label"], s)
                r["negative"] = p["value"] != "like"
                out.append(r)
            continue
        if m := re.search(
            r"我(?:和([A-Za-z]+)\s*)?(?:一起)?(去了|喝了|参加了|到访了)(.+)",
            s.replace("我和 ", "我和"),
        ):
            r = record(t, "episode", speaker, m[2], m[3], s)
            if m[1]:
                r["participants"] = [m[1]]
            if m[2] in ("去了", "到访了"):
                r["location"] = m[3]
            out.append(r)
            continue
        if m := re.search(
            r"\bI (?:really |also |just |recently |actually |finally |even )?("
            + EVENT
            + r") (.+)",
            s,
            re.I,
        ):
            r = record(t, "episode", speaker, m[1].lower(), m[2], s)
            r["participants"] = re.findall(r"\bwith ([A-Z][a-z]+)\b", s)
            loc = re.search(r"\b(?:in|to|at) ([A-Z][a-z]+(?: [A-Z][a-z]+)?)\b", s)
            if loc:
                r["location"] = loc[1]
            out.append(r)
            continue
        if m := re.search(
            r"\bI (?:really )?(like|love|enjoy|dislike|hate|don't like|no longer like|live in|work as|work at|have|own|prefer) (.+)",
            s,
            re.I,
        ):
            rel = m[1].lower()
            value = m[2].split(",")[0]
            if rel in (
                "like",
                "love",
                "enjoy",
                "dislike",
                "hate",
                "don't like",
                "no longer like",
            ):
                r = record(t, "fact", speaker, "likes", value, s)
                r["negative"] = rel in (
                    "hate",
                    "dislike",
                    "don't like",
                    "no longer like",
                )
            else:
                r = record(t, "fact", speaker, rel, value, s)
            out.append(r)
        elif m := re.search(
            r"\bI(?:'m| am) (?:a |an )?(keen on |interested in |from |passionate about |studying )(.+)",
            s,
            re.I,
        ):
            out.append(record(t, "fact", speaker, m[1].strip(), m[2], s))
        elif m := re.search(
            r"\bmy (wife|husband|son|daughter|sister|brother|dog|cat)(?:'s name is| is named| named|,)? ([A-Z][a-z]+)\b",
            s,
        ):
            out.append(record(t, "fact", speaker, m[1], m[2], s))
    return out


META = {
    "greeting",
    "reaction",
    "thanks",
    "asks about",
    "agrees",
    "asked",
    "said",
    "says",
    "speaker",
    "question",
    "agrees_with",
    "told",
    "replied",
}
ALIASES = {
    "likes": (
        "like",
        "love",
        "loves",
        "enjoy",
        "enjoys",
        "prefer",
        "prefers",
        "喜欢",
        "喜爱",
    ),
    "live in": ("lives in", "living in", "moved to", "住在", "搬到", "搬到了"),
    "work at": ("works at", "employed at", "在...工作", "在…工作", "工作于"),
    "occupation": ("work as", "works as", "job", "职业"),
    "spouse": (
        "wife",
        "husband",
        "married to",
        "partner",
        "老婆",
        "老公",
        "配偶",
        "妻子",
        "丈夫",
    ),
    "child": (
        "daughter",
        "son",
        "has_kids",
        "kid",
        "kids",
        "children",
        "女儿",
        "儿子",
        "孩子",
    ),
    "parent": ("mother", "father", "妈妈", "爸爸"),
}
RELATIONS = {a: k for k, aliases in ALIASES.items() for a in aliases}
NEGATIVE = {
    "dislike",
    "dislikes",
    "hate",
    "hates",
    "don't like",
    "doesn't like",
    "do not like",
    "does not like",
    "no longer like",
    "no longer likes",
    "不喜欢",
    "不再喜欢",
    "讨厌",
}


def normalize_relation(relation, negative=False, kind="fact"):
    key = norm(relation).replace("’", "'")
    spaced = key.replace("_", " ")
    if spaced in NEGATIVE or spaced in RELATIONS or spaced in ALIASES:
        key = spaced
    if key in NEGATIVE:
        return "likes", True
    if kind == "episode" and key in ("moved to", "搬到", "搬到了"):
        return key, negative
    return RELATIONS.get(key, key), negative


ACK = re.compile(
    r"(?:hi|hello|hey|thanks(?: a lot)?|thank you|ok(?:ay)?|sure|yeah|yes|no|sounds (?:good|great)|great|bye|你好|您好|谢谢(?:你)?|嗯+|好(?:的)?|行|再见)",
    re.I,
)


def is_question(line):
    s = line.strip()
    if not s:
        return False
    if s.endswith(("?", "？", "吗", "呢")):
        return True
    return bool(
        re.match(
            r"^(?:(?:what|where|why|when|who|which|how)\s+(?:is|are|do|does|did|was|were|can|will|would|have|has|should)\b|(?:did|do|does|are|is|can|could|will|would|have|has)\s+(?:you|he|she|they|we|i|it)\b|(?:请问)?(?:你|您)(?:知道吗|觉得呢|有没有|能否|是否|在哪|怎么|喜欢什么))",
            s,
            re.I,
        )
    )


def no_statement(text):
    parts = [
        s.strip()
        for s in re.split(r"[。!！;；，,\n]|(?<=[?？])|\.(?=\s|$)", text)
        if s.strip()
    ]
    return all(ACK.fullmatch(p) or is_question(p) for p in parts)


def _indexed(text):
    # Keep offsets so the database always stores a literal span of the original.
    chars, offsets = [], []
    for i, c in enumerate(text):
        for v in unicodedata.normalize("NFKC", c).casefold():
            if v.isspace() or unicodedata.category(v).startswith("P"):
                continue
            chars.append(v)
            offsets.append(i)
    return "".join(chars), offsets


def span(quote, text, *, fuzzy=True):
    if quote in text and any(c.isalnum() for c in quote):
        return quote
    key, _ = _indexed(quote)
    body, indices = _indexed(text)
    pos = body.find(key)
    if pos < 0 and fuzzy:
        words = set(re.findall(r"\w+", quote.casefold()))
        if len(words) >= 3:

            def coverage(sentence):
                return len(
                    words.intersection(re.findall(r"\w+", sentence.casefold()))
                ) / len(words)

            best = max(re.split(r"(?<=[.!?。！？;；])", text), key=coverage)
            if coverage(best) >= 0.7:
                return best.strip()
    if not key or pos < 0:
        return ""
    return text[indices[pos] : indices[pos + len(key) - 1] + 1]


def mentioned(name, context):
    if not isinstance(name, str) or not name.strip():
        return False
    name = " ".join(name.casefold().split())
    token = re.escape(name)
    if name[0].isascii() and name[0].isalnum():
        token = r"(?<![a-z0-9])" + token
    if name[-1].isascii() and name[-1].isalnum():
        token += r"(?:[’']s|s)?(?![a-z0-9])"
    return any(re.search(token, " ".join(x.casefold().split())) for x in context)


def align_object(r, quote, rel, negative):
    """Align a proposed slot to an unambiguous original-language value.
    Never add records here or override a compound value.
    """
    line = quote.strip(" 。！.!")
    if r["kind"] == "fact":
        if rel in ("likes", "hobby"):
            pref = re.fullmatch(
                r"我(?:现在|一直|很|非常|特别|最)?(不再喜欢|不喜欢|喜欢|讨厌)([^，,。！？、和及]{1,24}?)了?",
                line,
            )
            if pref:
                rel, negative = "likes", pref[1] != "喜欢"
                r["value"] = base().ALIASES.get(pref[2], pref[2])
            elif m := re.match(
                r"^I (no longer like|don['’]t like|do not like|dislike|hate|like|love|enjoy) ([^,.;!?]+)",
                line,
                re.I,
            ):
                obj = m[2].strip()
                if not re.search(r"\b(?:and|but|or|except|because)\b", obj, re.I) and (
                    norm(obj) == norm(r["value"])
                    or re.search(r",\s*(?:that['’]s why|so)\b", line, re.I)
                ):
                    rel, negative = "likes", m[1].lower() not in (
                        "like",
                        "love",
                        "enjoy",
                    )
                    r["value"] = obj
            elif rel == "hobby" and re.fullmatch(
                r"I play (?:the )?" + re.escape(r["value"]), line, re.I
            ):
                rel = "plays"
        if rel == "live in":
            loc = re.fullmatch(
                r"我(?:现在|已经|目前|刚)?(?:搬到了|住在|搬到|搬去了)([^，,。！？]{1,20}?)了?",
                line,
            )
            if loc:
                r["value"] = loc[1]
    return rel, negative


def rejection(r, t, history=None):
    """Normalize in place and return the first failed guard, if any."""
    if not isinstance(r, dict) or r.get("source") != t["dia_id"]:
        return "source"
    if r.get("kind") not in ("fact", "episode") or type(r.get("negative")) is not bool:
        return "type"
    if not all(
        isinstance(r.get(k), str) and r[k].strip()
        for k in ("subject", "relation", "value", "quote")
    ):
        return "required"
    quote = span(r["quote"], t["text"])
    if not quote:
        return "quote"
    # Repair an acknowledgement cited instead of a unique literal activity.
    value = r["value"].strip()
    if (
        len(value) >= 4
        and not mentioned(value, [quote])
        and re.match(r"^(?:yeah|yes|thanks|okay|wow)\b", quote, re.I)
    ):
        matches = [
            part.strip()
            for part in re.split(r"(?<=[.!?。！？])", t["text"])
            if mentioned(value, [part])
        ]
        if len(matches) == 1 and not is_question(matches[0]):
            quote = matches[0]
    if no_statement(quote):
        return "question_or_ack"
    r["quote"] = quote
    rel, neg = normalize_relation(r["relation"], r["negative"], r["kind"])
    if not rel or not norm(r["value"]):
        return "required"
    if rel in META:
        return "meta"
    # Do not publish intended actions as completed events. Preserve the
    # original modality when the proposed object is just a place or date.
    if rel == "status" and re.search(
        r"\b(?:will|would|might|could) be\b|[’']ll be\b", quote, re.I
    ):
        rel = "plan"
        r["value"] = quote.strip()
    if (r["kind"] == "episode" or rel in ("studying", "hobby", "likes")) and re.search(
        r"\b(?:might|could|hope to|want to|considering|thinking about|looking into|researching|will|would|tomorrow)\b|[’']ll\b|^(?:(?:I|we)(?:['’]m|['’]re| am| are)? )?(?:gonna |going to |off to |thinking (?:of|about) |planning to |plan to |intend to |will )|^(?:我|我们)?(?:考虑|准备|计划|打算|明天要)",
        quote,
        re.I,
    ):
        rel = (
            "status"
            if re.search(r"\b(?:researching|looking into)\b", quote, re.I)
            else "plan"
        )
        r["kind"] = "fact"
        r["value"] = quote.strip()
        r["participants"] = (
            [v for v in r.get("participants", []) if mentioned(v, [quote])]
            if isinstance(r.get("participants"), list)
            else []
        )
    if rel == "plan":
        r["kind"] = "fact"
    rel, neg = align_object(r, quote, rel, neg)
    r["relation"], r["negative"] = rel, neg
    speaker = t["speaker_id"]
    context = [
        s
        for row in [t, *list(history or ())[-HISTORY_SIZE:]]
        for s in (row["text"], row["speaker_id"])
    ]
    subject = r["subject"].strip()
    if norm(subject) in ("i", "me", "my", "我") or norm(subject) == norm(speaker):
        subject = speaker
        if re.match(r"^(?:he|she|they)\b", quote.strip(), re.I):
            return "third_person_subject"
        if re.search(r"\b(?:you|your)\b", quote, re.I) and not re.search(
            r"\b(?:i|me|my|we|our)\b", quote, re.I
        ):
            return "second_person_subject"
    elif norm(subject) in (
        "he",
        "she",
        "it",
        "they",
        "them",
        "their",
        "his",
        "her",
        "him",
        "us",
        "our",
        "you",
        "we",
        "他",
        "她",
        "他们",
        "你",
        "我们",
    ) or not mentioned(subject, context):
        return "subject"
    r["subject"] = subject
    location = r.get("location")
    if not location and r["kind"] == "episode":
        # Only restore a missing slot from an explicit locative in this quote.
        loc = re.search(
            r"\b(?i:in|at|to) (?:the |a |an )?((?i:(?:LGBTQ\+? )?support group|park|caf[eé]|beach|museum|support group|lake|hospital|school|library|gym|church)|(?!(?:May|June|July|March|April|August|September|October|November|December|January|February)\b)[A-Z][a-z]+(?: [A-Z][a-z]+){0,2})\b",
            quote,
        )
        if loc:
            location = loc[1]
    r["location"] = location.strip() if mentioned(location, context) else ""
    people = r.get("participants")
    cleaned = []
    for person in people if isinstance(people, list) else []:
        if not mentioned(person, context):
            continue
        person = person.strip()
        if norm(person) in {
            "us",
            "you",
            "we",
            "them",
            "me",
            "i",
            "he",
            "she",
            "他",
            "我",
            "你",
            "他们",
        }:
            continue
        # A vocative ("Thanks, Maria!") alone does not establish participation.
        if not mentioned(person, [quote]) and re.match(
            r"^(?:thanks|thank you|hello|hi|hey)[, ]+" + re.escape(person) + r"[!.,?]",
            t["text"],
            re.I,
        ):
            continue
        if person not in cleaned:
            cleaned.append(person)
    r["participants"] = cleaned
    ts = t.get("recorded_at") or t.get("timestamp")
    time = r.get("time_text")
    time = span(time, t["text"], fuzzy=False) if isinstance(time, str) else ""
    if not time:
        time = time_of(quote, ts)[0] if ts else ""
        if (
            ts
            and not time
            and r["kind"] == "episode"
            and len(re.split(r"[.!?。！？;；]+", t["text"].rstrip(".!?。！？;；"))) == 1
        ):
            time = time_of(t["text"], ts)[0]
    r["time_text"] = time.strip()
    return None


def validate(r, t, history=None):
    why = rejection(r, t, history)
    if why in ("source", "type", "required", "quote"):
        raise ValueError("invalid record: " + why)
    return why is None


def checked_model(records, t, history=None, *, rejected=None):
    if not isinstance(records, list):
        raise ValueError("model must return a list")
    approved = []
    for r in records:
        why = rejection(r, t, history)
        if not why:
            approved.append(r)
        elif rejected is not None:
            rejected.append(dict(reason=why, record=r))
    return approved
