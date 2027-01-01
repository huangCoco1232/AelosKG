from contextlib import nullcontext
import sqlite3, json, re, uuid
from pathlib import Path
from collections import deque
from datetime import datetime
import networkx as nx
from .extract import norm, time_of, rules, validate, checked_model
from . import model, personal

TABLES = "turns entities facts episodes participants evidence".split()


class Memory:
    def __init__(self, path, extractor=rules, readonly=False, shared=False):
        self.db = sqlite3.connect(
            Path(path).resolve().as_uri() + "?mode=ro" if readonly else path,
            uri=readonly,
            check_same_thread=not shared,
        )
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        if not readonly:
            self.db.executescript(Path(__file__).with_name("schema.sql").read_text())
        self.extractor = personal.extract if extractor == "qwen" else extractor
        self.windows = {}
        self.graphs = {}
        self.readonly = readonly

    def close(self):
        self.windows.clear()
        self.graphs.clear()
        self.db.close()

    def end_session(self, scope_id):
        self.windows.pop(scope_id, None)

    def rows(self, s, table, where="1", *args):
        if table not in TABLES:
            raise ValueError(table)
        return [
            dict(x)
            for x in self.db.execute(
                f"SELECT * FROM {table} WHERE scope_id=? AND ({where}) ORDER BY rowid",
                (s, *args),
            )
        ]

    def confirm_alias(self, s, person, alias):
        key = "person:" + norm(person)
        if not alias.strip() or not self.rows(s, "entities", "entity_id=?", key):
            raise ValueError("unknown person")
        for row in self.rows(s, "entities", "type='person'"):
            if norm(alias) in [norm(row["name"]), *json.loads(row["aliases"])]:
                raise ValueError("ambiguous alias")
        row = self.rows(s, "entities", "entity_id=?", key)[0]
        with self.db:
            self.db.execute(
                "UPDATE entities SET aliases=? WHERE scope_id=? AND entity_id=?",
                (json.dumps(json.loads(row["aliases"]) + [norm(alias)]), s, key),
            )
        self.graphs.pop(s, None)

    def key(self, s, name, kind="person"):
        key = kind + ":" + norm(name)
        if kind == "person":
            for row in self.rows(s, "entities", "type='person' AND aliases!='[]'"):
                if norm(name) in json.loads(row["aliases"]):
                    return row["entity_id"]
        return key

    def entity(self, s, name, kind="person"):
        key = self.key(s, name, kind)
        self.db.execute(
            "INSERT OR IGNORE INTO entities(scope_id,entity_id,type,name) VALUES(?,?,?,?)",
            (s, key, kind, name),
        )
        return key

    def ingest_turn(self, scope_id, turn, retry=False, *, lock=None):
        with lock or nullcontext():
            return self._ingest_turn(scope_id, turn, retry, lock)

    def _ingest_turn(self, scope_id, turn, retry, lock):
        s = scope_id
        if self.readonly:
            raise PermissionError("frozen")
        keys = ("dia_id", "session_id", "speaker_id", "recorded_at", "text")
        t = {k: turn[k] for k in keys}
        if not s or not all(isinstance(v, str) and v.strip() for v in t.values()):
            raise ValueError("invalid turn")
        datetime.fromisoformat(t["recorded_at"])
        d = t["dia_id"]
        old = self.rows(s, "turns", "dia_id=?", d)
        if old:
            if any(
                old[0][k] != (self.key(s, t[k]) if k == "speaker_id" else t[k])
                for k in keys
            ):
                raise ValueError("conflicting turn ID " + d)
            if not retry or old[0]["state"] not in ("failed", "pending"):
                return dict(state="skipped", records=[])
        else:
            with self.db:
                who = self.entity(s, t["speaker_id"])
                self.db.execute(
                    "INSERT INTO turns VALUES(?,?,?,?,?,?,'pending','')",
                    (s, d, t["session_id"], who, t["recorded_at"], t["text"]),
                )
        session = t["session_id"]
        if s not in self.windows or self.windows[s][0] != session:
            self.windows[s] = (session, deque(maxlen=model.HISTORY_SIZE))
        history = self.windows[s][1]
        if old:
            prior = self.db.execute(
                """SELECT dia_id,session_id,name AS speaker_id,recorded_at,text FROM turns t JOIN entities e ON t.scope_id=e.scope_id AND t.speaker_id=e.entity_id WHERE t.scope_id=? AND session_id=? AND t.rowid<(SELECT rowid FROM turns WHERE scope_id=? AND dia_id=?) ORDER BY t.rowid DESC LIMIT ?""",
                (s, session, s, d, model.HISTORY_SIZE),
            )
            context = list(reversed([dict(x) for x in prior]))
        else:
            context = list(history)
        try:
            audit = {}
            if lock:
                lock.release()
            try:
                if self.extractor is personal.extract:
                    candidates = self.extractor(t, context, audit=audit)
                else:
                    candidates = self.extractor(t, context)
            finally:
                if lock:
                    lock.acquire()
            if not isinstance(candidates, list):
                raise ValueError("invalid extractor output")
            records = []
            rejected = [item["record"] for item in audit.get("rejected", [])]
            if self.extractor is model.extract or getattr(
                self.extractor, "model_output", False
            ):
                accepted = checked_model(candidates, t, context)
                rejected = [x for x in candidates if x not in accepted]
                candidates = accepted
            with self.db:
                for r in candidates:
                    if not validate(r, t, context):
                        rejected.append(r)
                        continue
                    mid, op = self._write(s, t, r)
                    self.db.execute(
                        "INSERT OR IGNORE INTO evidence VALUES(?,?,?,?,?)",
                        (s, r["kind"], mid, d, r["quote"]),
                    )
                    records.append(dict(id=mid, op=op, **r))
                state = "accepted" if records else ("rejected" if rejected else "empty")
                self.db.execute(
                    "UPDATE turns SET state=?,error=? WHERE scope_id=? AND dia_id=?",
                    (
                        state,
                        (
                            json.dumps(
                                audit.get("rejected") or rejected, ensure_ascii=False
                            )
                            if rejected
                            else ""
                        ),
                        s,
                        d,
                    ),
                )
            return dict(
                state=state,
                records=records,
                rejected=rejected,
                **({"fallback": audit["fallback"]} if "fallback" in audit else {}),
            )
        except Exception as exc:
            with self.db:
                self.db.execute(
                    "UPDATE turns SET state='failed',error=? WHERE scope_id=? AND dia_id=?",
                    (str(exc), s, d),
                )
            return dict(state="failed", error=str(exc), records=[])
        finally:
            if not old:
                history.append(t)
            self.graphs.pop(s, None)

    def _write(self, s, t, r):
        uid = uuid.uuid4().hex
        who = self.entity(s, r["subject"])
        rel = norm(r["relation"])
        val = r["value"].strip()
        ts = t["recorded_at"]
        if r["kind"] == "episode":
            time_text, date = time_of(r.get("time_text") or r["quote"], ts)
            place = self.entity(s, r["location"], "place") if r["location"] else None
            if date and len(date) == 10:
                for ep in self.rows(
                    s,
                    "episodes",
                    "event_type=? AND event_time=? AND location_id IS ? AND detail=?",
                    rel,
                    date,
                    place,
                    val,
                ):
                    if self.rows(
                        s,
                        "participants",
                        "episode_id=? AND role='actor' AND entity_id=?",
                        ep["episode_id"],
                        who,
                    ):
                        uid = ep["episode_id"]
                        break
            op = (
                "supplement" if self.rows(s, "episodes", "episode_id=?", uid) else "new"
            )
            self.db.execute(
                "INSERT OR IGNORE INTO episodes VALUES(?,?,?,?,?,?,?)",
                (s, uid, rel, date, time_text or r.get("time_text", ""), place, val),
            )
            for person in [r["subject"]] + r["participants"]:
                key = self.entity(s, person)
                self.db.execute(
                    "INSERT OR IGNORE INTO participants VALUES(?,?,?,?)",
                    (s, uid, key, "actor" if key == who else "with"),
                )
            return uid, op
        kind = (
            "person"
            if rel
            in (
                "wife",
                "husband",
                "brother",
                "sister",
                "daughter",
                "son",
                "friend",
                "spouse",
                "child",
                "parent",
                "sibling",
                "colleague",
            )
            else "place" if rel in ("from", "live in") else "item"
        )
        obj = self.entity(s, val, kind)
        polarity = int(not r["negative"])
        direct = who == self.entity(s, t["speaker_id"])
        uncertain = re.search(r"maybe|perhaps|might|可能|也许|好像", t["text"], re.I)
        status = "current" if direct and not uncertain else "pending"
        op = "new"
        for f in self.rows(s, "facts", "subject_id=? AND relation=?", who, rel):
            if f["object"] != obj and rel not in (
                "live in",
                "name",
                "birth date",
                "birthday",
            ):
                continue
            if f["status"] == "historical":
                continue
            if (
                f["object"] == obj
                and polarity == f["polarity"]
                and f["status"] == status
            ):
                return f["fact_id"], "supplement"
            if f["status"] == "current" and status == "current":
                if ts < f["valid_from"] or (
                    rel == "likes"
                    and not re.search(
                        r"不喜欢|不再|讨厌|现在|改成|改喝|no longer|not like|dislike|hate|now|anymore|switched|again|重新",
                        r["quote"],
                        re.I,
                    )
                ):
                    status = "pending"
                    continue
                self.db.execute(
                    "UPDATE facts SET valid_to=?,status='historical' WHERE scope_id=? AND fact_id=?",
                    (ts, s, f["fact_id"]),
                )
                op = "update"
        self.db.execute(
            "INSERT INTO facts VALUES(?,?,?,?,?,?,?,?,?)",
            (s, uid, who, rel, obj, polarity, ts, None, status),
        )
        return uid, op if status == "current" else "pending"

    def graph(self, s):
        if s in self.graphs:
            return self.graphs[s]
        g = nx.Graph(scope_id=s)
        for e in self.rows(s, "entities"):
            g.add_node(e["entity_id"], **e)
        for f in self.rows(s, "facts"):
            mid = f["fact_id"]
            g.add_node(mid, kind="fact", **f)
            g.add_edge(mid, f["subject_id"], role="subject")
            g.add_edge(mid, f["object"], role="object")
        for ep in self.rows(s, "episodes"):
            mid = ep["episode_id"]
            g.add_node(mid, kind="episode", **ep)
            if ep["location_id"]:
                g.add_edge(mid, ep["location_id"], role="place")
        for p in self.rows(s, "participants"):
            g.add_edge(p["episode_id"], p["entity_id"], role=p["role"])
        self.graphs[s] = g
        return g

    def retrieve(self, scope_id, question, **opts):
        from .read import retrieve

        return retrieve(self, scope_id, question, **opts)
