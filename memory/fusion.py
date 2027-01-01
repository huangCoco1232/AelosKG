"""Smalltalk-KG is the dialogue controller. SQLite owns long-term evidence."""

import re
from datetime import datetime, timezone

from longterm import Memory
from longterm.adapter import online
from src.kg_pipeline.preferences import ALIASES, blocked


def mentions(text, alias):
    if alias.isascii():
        return bool(re.search(r"\b" + re.escape(alias) + r"\b", text, re.I))
    return alias in text


class Fusion:
    def __init__(self, path, extractor="qwen"):
        self.memory = Memory(path, extractor=extractor, shared=True)
        self.memory.db.execute("""CREATE TABLE IF NOT EXISTS rdf_links(
        scope_id TEXT,dia_id TEXT,person TEXT,episode TEXT,topic TEXT,
        PRIMARY KEY(scope_id,dia_id),UNIQUE(scope_id,episode),
        FOREIGN KEY(scope_id,dia_id) REFERENCES turns(scope_id,dia_id))""")

    def record(self, turn, episode, ctx):
        s = getattr(turn, "scope_id", None) or turn.person_id
        speaker = getattr(turn, "speaker_id", None) or turn.person_id

        t = online(
            turn.session_id,
            turn.turn_id,
            speaker,
            turn.timestamp or datetime.now(timezone.utc).isoformat(),
            turn.text,
        )
        m = self.memory
        r = m.ingest_turn(s, t)
        topic = ctx["context"]["current_topic_iri"]
        with m.db:
            m.db.execute(
                "INSERT INTO rdf_links VALUES(?,?,?,?,?)",
                (s, t["dia_id"], turn.person_id, episode, topic),
            )
        ctx["memory_write"] = {k: r[k] for k in ("state", "error") if k in r}
        ctx["memory_write"]["operations"] = [x["op"] for x in r.get("records", [])]
        if getattr(turn, "ingest_only", False):
            return
        ctx["memory_evidence"] = self.retrieve(
            s, turn.text, ctx["restrictions"], t["dia_id"], topic
        )

    def retrieve(self, s, q, blocks=(), exclude=None, topic=None):
        m = self.memory
        typed = self.targeted(s, q, exclude, blocks)
        if typed is not None:
            return typed
        raw_query = q
        # Online scopes identify one speaker. LoCoMo scopes contain two speakers.
        if s.startswith("p-") and re.search(r"\b(?:I|my|me)\b|我", q, re.I):
            q = f"{s} {q}"
        bundle = m.retrieve(s, q, limit=12, fallback=False)
        items = []
        for ev in bundle["evidence"]:
            if ev["dia_id"] == exclude:
                continue
            if s.startswith("p-"):
                # Use only the admitted clauses. Another clause from the same
                # turn may now describe a superseded fact.
                ids = {x["id"] for x in ev["memories"]}
                quotes = [
                    row[1]
                    for row in m.db.execute(
                        "SELECT memory_id,quote FROM evidence WHERE scope_id=? AND dia_id=?",
                        (s, ev["dia_id"]),
                    )
                    if row[0] in ids
                ]
                ev = dict(ev, text="。".join(dict.fromkeys(quotes)))
                if re.search("[一-鿿]", raw_query):

                    def terms(text):
                        return set(re.findall(r"(?=([一-鿿]{2}))", text)) | set(
                            re.findall(r"[a-z0-9]{2,}", text.lower())
                        )

                    if not (terms(raw_query) & terms(ev["text"])) - {
                        "我在",
                        "我去",
                        "去了",
                        "我现",
                        "现在",
                        "我喜",
                        "喜欢",
                        "我不",
                        "我会",
                        "的是",
                        "是在",
                        "时候",
                        "什么",
                        "昨天",
                        "今天",
                        "了我",
                        "我的",
                        "我住",
                        "住在",
                    }:
                        continue
            # Keep preference decisions in the existing deterministic controller.
            if any(
                x.get("relation") == "likes"
                and any(
                    mentions(x.get("value", ""), alias) or mentions(ev["text"], alias)
                    for alias in ALIASES
                )
                for x in ev["memories"]
            ):
                continue
            if any(
                mentions(ev["text"], alias) and blocked(key, blocks)
                for alias, key in ALIASES.items()
            ):
                continue
            link = m.db.execute(
                "SELECT episode,topic FROM rdf_links WHERE scope_id=? AND dia_id=?",
                (s, ev["dia_id"]),
            ).fetchone()
            if link is None:
                continue
            items.append(
                dict(
                    dia_id=ev["dia_id"],
                    speaker=ev["speaker"],
                    recorded_at=ev["recorded_at"],
                    text=ev["text"],
                    episode=link[0],
                    topic=link[1],
                    memory_ids=[x["id"] for x in ev["memories"]],
                    event_times=[
                        x["event_time"] for x in ev["memories"] if x.get("event_time")
                    ],
                )
            )
        if topic and not topic.endswith(":other"):
            items.sort(key=lambda t: t["topic"] != topic)
        return items[:4]

    def targeted(self, s, q, exclude, blocks):
        """Read typed nodes for first-person questions, including zero lexical overlap."""
        if not s.startswith("p-") or not re.search(r"我|\b(?:i|my|me)\b", q, re.I):
            return None
        if not re.search(
            r"什么|哪里|哪儿|哪座|哪种|哪个|谁|哪天|[?？]|还记得|\b(?:where|what|who|remember)\b",
            q,
            re.I,
        ):
            return None
        intents = [
            (r"住|搬到|\blive[sd]?\b|\bliving\b", ("live in",)),
            (r"名字|我叫|\bname\b", ("name",)),
            (r"工作|上班|\bwork\b", ("work at",)),
            (r"打算|计划|\bplan", ("plan",)),
            (r"乐器|我会|\binstrument|\bplay\b", ("plays",)),
            (
                r"爱好|喜欢什么|兴趣|\bhobb|what do i (?:like|love)",
                ("likes", "hobby", "plays", "keen on"),
            ),
        ]
        relations = next(
            (v for pattern, v in intents if re.search(pattern, q, re.I)), None
        )
        if not relations:
            return None
        past = bool(
            re.search(
                r"曾经|以前|之前|过去|previously|used to|before|formerly", q, re.I
            )
        )
        m = self.memory
        graph = m.graph(s)
        who = m.key(s, s)
        rows = []
        for mid in graph[who] if who in graph else ():
            f = graph.nodes[mid]
            if f.get("subject_id") != who or f.get("relation") not in relations:
                continue
            if (
                f["status"] != ("historical" if past else "current")
                or not f["polarity"]
            ):
                continue
            value = graph.nodes[f["object"]]["name"]
            ev = m.db.execute(
                """SELECT e.dia_id,e.quote,l.episode,l.topic,t.recorded_at
              FROM evidence e JOIN rdf_links l USING(scope_id,dia_id)
              JOIN turns t USING(scope_id,dia_id)
              WHERE e.scope_id=? AND e.memory_id=? AND e.dia_id!=?
              ORDER BY t.recorded_at DESC LIMIT 1""",
                (s, mid, exclude or ""),
            ).fetchone()
            if not ev or any(
                mentions(ev["quote"], a) or mentions(value, a) for a in ALIASES
            ):
                continue
            rows.append(
                dict(
                    dia_id=ev["dia_id"],
                    speaker=s,
                    recorded_at=ev["recorded_at"],
                    text=ev["quote"],
                    episode=ev["episode"],
                    topic=ev["topic"],
                    memory_ids=[mid],
                    event_times=[],
                    relation=f["relation"],
                    value=value,
                    status=f["status"],
                )
            )
        return sorted(rows, key=lambda x: x["recorded_at"], reverse=True)[:4]

    @staticmethod
    def answer_known(turn, ctx):
        """For unambiguous recall, speak only what the selected source establishes."""
        q = turn.text
        ev = ctx.get("memory_evidence", [])
        if ctx["decision"]["event"] == "chat" and re.fullmatch(
            r"(?:你好|嗨|您好)?[，, ]*(?:小乐|机器人)?[，, ]*你(?:现在|正在|在)?(?:做什么|干什么|干嘛)[呢呀吗？?。！! ]*",
            q,
        ):
            return "我正在听你说话呢。想聊点什么？"
        if not ev or ctx["decision"]["event"] != "chat":
            return None
        zh = bool(re.search("[一-鿿]", q))
        if not zh and not turn.lang.lower().startswith("en"):
            return None
        top = ev[0]
        if (
            top.get("relation") == "live in"
            and len(ev) == 1
            and re.search(r"哪|where", q, re.I)
        ):
            value = top["value"]
            old = top["status"] == "historical"
            if zh:
                return f"你以前住在{value}。" if old else f"你现在住在{value}。"
            return f"You used to live in {value}." if old else f"You live in {value}."
        if (
            len(ev) == 1
            and len(top["event_times"]) == 1
            and re.search(r"^when\b|什么时候|何时|哪年|哪天", q, re.I)
        ):
            date = top["event_times"][0]
            # Require event-specific overlap beyond the time expression.
            if zh:
                query = re.sub("我|什么时候|何时|哪年|哪天|[了的在去是？?]", "", q)
                if len(query) >= 2 and query in top["text"]:
                    pieces = date.split("-")
                    return (
                        "你说的是"
                        + "".join(str(int(v)) + u for v, u in zip(pieces, "年月日"))
                        + "。"
                    )
            else:
                from longterm.read import tokens

                if len(tokens(q) & tokens(top["text"])) >= 2:
                    return (
                        ("That was on " if len(date) == 10 else "That was in ")
                        + date
                        + "."
                    )
        return None
