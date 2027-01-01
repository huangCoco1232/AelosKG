from __future__ import annotations
from typing import Dict, Any, List, Optional, Iterable, Tuple
from pathlib import Path
from decimal import Decimal
import json
import time

from rdflib import ConjunctiveGraph, Graph, Namespace, URIRef, Literal
from rdflib.namespace import RDF, XSD
from pyshacl import validate as shacl_validate

from ..store import KGStore, WriteResult
from ..utils import graph_for, to_xsd_datetime, episode_iri, person_iri, topic_iri, slug

EX = Namespace("https://example.org/kg#")
WD = Namespace("http://www.wikidata.org/entity/")
PROV = Namespace("http://www.w3.org/ns/prov#")

STATIC_GRAPH_IRI = URIRef("urn:kg:G_static")


def _default_shapes_path() -> str:
    here = Path(__file__).resolve()
    candidates = [
        here.parents[4] / "configs" / "shapes.ttl",
        here.parents[3] / "configs" / "shapes.ttl",
        Path.cwd() / "configs" / "shapes.ttl",
    ]
    for p in candidates:
        if p.exists():
            return str(p)
    return str(candidates[-1])


def _episode_triples(ep: Dict[str, Any]) -> Tuple[URIRef, List[Tuple[URIRef, URIRef, Any]]]:
    eiri = episode_iri(ep["episode_id"])
    piri = person_iri(ep["person_id"])
    t = ep.get("topic", {}) or {}
    q = ep.get("qualifiers", {}) or {}

    triples: List[Tuple[URIRef, URIRef, Any]] = []

    # Typen & Relation Person -> Episode
    triples += [
        (piri, RDF.type, EX.Person),
        (eiri, RDF.type, EX.Episode),
        (piri, EX.hasEpisode, eiri),
    ]

    # IDs & Zeit
    triples += [
        (eiri, EX.episodeId, Literal(ep["episode_id"], datatype=XSD.string)),
        (eiri, EX.validFrom, Literal(to_xsd_datetime(ep["valid_from"]), datatype=XSD.dateTime)),
        (eiri, EX.validTo,   Literal(to_xsd_datetime(ep["valid_to"]),   datatype=XSD.dateTime)),
    ]

    # Qualifier
    if "level" in q:
        triples.append((eiri, EX.level, Literal(int(q["level"]), datatype=XSD.integer)))
    if "trend" in q:
        triples.append((eiri, EX.trend, Literal(int(q["trend"]), datatype=XSD.integer)))
    if "duration" in q and q["duration"]:
        triples.append((eiri, EX.duration, Literal(str(q["duration"]), datatype=XSD.string)))
    if "confidence" in q:
        try:
            conf_dec = Decimal(str(q["confidence"]))
        except Exception:
            conf_dec = Decimal("0")
        triples.append((eiri, EX.confidence, Literal(conf_dec, datatype=XSD.decimal)))

    # NEU: Geronto-Qualifier
    if q.get("time_of_day"):
        triples.append((eiri, EX.timeOfDay, Literal(str(q["time_of_day"]), datatype=XSD.string)))
    if "mood" in q and q["mood"] is not None:
        triples.append((eiri, EX.mood, Literal(int(q["mood"]), datatype=XSD.integer)))
    if "energy" in q and q["energy"] is not None:
        triples.append((eiri, EX.energy, Literal(int(q["energy"]), datatype=XSD.integer)))
    if "pain_level" in q and q["pain_level"] is not None:
        triples.append((eiri, EX.painLevel, Literal(int(q["pain_level"]), datatype=XSD.integer)))

    # Topic
    if t.get("name"):
        toiri = topic_iri(t["name"])
        if toiri:
            triples += [
                (eiri, EX.aboutTopic, toiri),
                (toiri, RDF.type, EX.Topic),
            ]

    # Season
    if t.get("season"):
        triples.append((eiri, EX.season, Literal(t["season"], datatype=XSD.string)))

    # Place (Wikidata QID, außer Q0)
    pqid = t.get("place_qid")
    if pqid and pqid != "Q0":
        triples.append((eiri, EX.place, URIRef(f"http://www.wikidata.org/entity/{pqid}")))

    # Provenance
    prov = ep.get("provenance", {}) or {}
    if prov.get("timestamp"):
        triples.append(
            (eiri, PROV.generatedAtTime, Literal(to_xsd_datetime(prov["timestamp"]), datatype=XSD.dateTime))
        )

    return eiri, triples


class RDFLibSQLiteStore(KGStore):
    def __init__(self, db_path: str, *, persist: bool = True, logs_path: Optional[str] = None):
        self.db_path = db_path
        self.persist = persist
        self.logs_path = logs_path or "logs/kg_store.ndjson"
        Path(self.logs_path).parent.mkdir(parents=True, exist_ok=True)
        self.cg = ConjunctiveGraph()

        # ----------------- PERF caches -----------------
        # "Version" pro Person: wird bei jedem upsert_episode() inkrementiert
        self._person_version: Dict[str, int] = {}

        # Cache-Key für Views / Preferences, damit bei unverändertem KG nicht jedes Mal neu gebaut wird
        self._views_cache_key: Dict[str, tuple] = {}
        self._prefs_cache_key: Dict[str, tuple] = {}

        # Zeit-Bucketing für "now" in ensure_views (damit nicht jede Sekunde neu gebaut wird)
        # 0 => kein Bucketing (immer aktuelles now, aber langsamer)
        self.views_now_bucket_seconds: int = 60

        # ----------------- PERF: topic-state index -----------------
        # View: urn:kg:view:topic_state:{person_id}
        # subject = topic IRI
        #   ex:episodeCount, ex:lastEpisode, ex:lastValidFrom, ex:lastSeason, ex:lastPlace
        self._topic_state_cache_key: Dict[str, tuple] = {}
        self._topic_state_dirty: set[str] = set()

        self.cg.bind("ex", EX)
        self.cg.bind("wd", WD)
        self.cg.bind("prov", PROV)
        if self.persist:
            self._load()

    # ----------------- Infra -----------------

    def _log(self, rec: Dict[str, Any]) -> None:
        from time import strftime, gmtime
        rec = {"ts_iso": strftime("%Y-%m-%dT%H:%M:%SZ", gmtime()), **rec}
        with open(self.logs_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _load(self) -> None:
        p = Path(self.db_path)
        if p.exists() and p.stat().st_size > 0:
            self.cg.parse(str(p), format="nquads")

    def _save(self) -> None:
        if not self.persist:
            return
        p = Path(self.db_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        from tempfile import NamedTemporaryFile
        with NamedTemporaryFile(dir=p.parent, delete=False) as tmp:
            stage = Path(tmp.name)
        try:
            self.cg.serialize(destination=str(stage), format="nquads")
            stage.replace(p)
        finally:
            stage.unlink(missing_ok=True)

    def _graph(self, iri: URIRef) -> Graph:
        return Graph(store=self.cg.store, identifier=iri)

    # Optionales Dataset-weites SHACL
    def run_shacl(self, shapes_ttl_path: str, target_graph_iri: Optional[str] = None) -> List[Dict[str, Any]]:
        shapes_g = Graph(); shapes_g.parse(shapes_ttl_path, format="turtle")
        data_g = self.cg if target_graph_iri is None else self._graph(URIRef(target_graph_iri))
        conforms, r_graph, _ = shacl_validate(
            data_g, shacl_graph=shapes_g, inference='rdfs',
            abort_on_first=False, advanced=True
        )
        if conforms:
            return []
        SH = Namespace("http://www.w3.org/ns/shacl#")
        viol: List[Dict[str, Any]] = []
        for res in r_graph.subjects(RDF.type, SH.ValidationResult):
            d = {}
            for p, o in r_graph.predicate_objects(res):
                d[str(p)] = str(o)
            viol.append(d)
        return viol

    # ----------------- PERF: topic-state index helpers -----------------

    def _topic_state_view_iri(self, person_id: str) -> URIRef:
        return URIRef(f"urn:kg:view:topic_state:{person_id}")

    def _update_topic_state_incremental(
        self,
        *,
        person_id: str,
        topic: URIRef,
        episode: URIRef,
        valid_from_xsd: str,
        season: Optional[str],
        place: Optional[URIRef],
    ) -> None:
        """
        PERF: Inkrementelles Update des Topic-State Views.
        Semantik entspricht dem bisherigen Scan:
        - episodeCount++ pro Topic (nur bei INSERT)
        - lastEpisode/lastValidFrom/... wird ersetzt, wenn valid_from neuer ist (string compare)
        """
        v_ts = self._topic_state_view_iri(person_id)
        g_ts = self._graph(v_ts)

        # Count
        cur_cnt = next(g_ts.objects(topic, EX.episodeCount), None)
        try:
            cnt = int(cur_cnt.toPython()) if cur_cnt is not None else 0
        except Exception:
            cnt = int(str(cur_cnt)) if cur_cnt is not None else 0

        if cur_cnt is not None:
            g_ts.remove((topic, EX.episodeCount, None))
        g_ts.add((topic, EX.episodeCount, Literal(cnt + 1, datatype=XSD.integer)))

        # Last-* update
        cur_last_vf = next(g_ts.objects(topic, EX.lastValidFrom), None)
        cur_last_vf_str = str(cur_last_vf) if cur_last_vf is not None else ""

        if (cur_last_vf is None) or (valid_from_xsd > cur_last_vf_str):
            g_ts.remove((topic, EX.lastEpisode, None))
            g_ts.add((topic, EX.lastEpisode, episode))

            g_ts.remove((topic, EX.lastValidFrom, None))
            g_ts.add((topic, EX.lastValidFrom, Literal(valid_from_xsd, datatype=XSD.dateTime)))

            g_ts.remove((topic, EX.lastSeason, None))
            if season is not None:
                g_ts.add((topic, EX.lastSeason, Literal(season, datatype=XSD.string)))

            g_ts.remove((topic, EX.lastPlace, None))
            if place is not None:
                g_ts.add((topic, EX.lastPlace, place))

    def ensure_topic_state_view(self, person_id: str) -> None:
        """
        PERF: Baut (oder rebuilt) den Topic-State View.
        Rebuild ist O(#episodes), passiert aber nur bei "dirty" oder Cold Start.
        """
        ver = self._person_version.get(person_id, 0)
        cache_key = (ver,)

        if (person_id not in self._topic_state_dirty) and (self._topic_state_cache_key.get(person_id) == cache_key):
            return

        v_ts = self._topic_state_view_iri(person_id)
        g_ts = self._graph(v_ts)
        g_ts.remove((None, None, None))

        from collections import defaultdict

        counts: Dict[str, int] = defaultdict(int)
        last: Dict[str, Dict[str, Any]] = {}

        for ep, g in self._episodes_for_person(person_id, include_static=False, include_views=False):
            topic = next(g.objects(ep, EX.aboutTopic), None)
            if not topic:
                continue

            vf = next(g.objects(ep, EX.validFrom), None)
            if not vf:
                continue

            t_str = str(topic)
            counts[t_str] += 1

            ts_str = str(vf)
            cur = last.get(t_str)
            if (cur is None) or (ts_str > cur["valid_from"]):
                season = next(g.objects(ep, EX.season), None)
                place = next(g.objects(ep, EX.place), None)
                last[t_str] = {
                    "episode": ep,
                    "valid_from": ts_str,
                    "season": str(season) if season is not None else None,
                    "place": place if place is not None else None,
                }

        for t_str, cnt in counts.items():
            tiri = URIRef(t_str)
            g_ts.add((tiri, EX.episodeCount, Literal(cnt, datatype=XSD.integer)))

            meta = last.get(t_str)
            if meta:
                g_ts.add((tiri, EX.lastEpisode, meta["episode"]))
                g_ts.add((tiri, EX.lastValidFrom, Literal(meta["valid_from"], datatype=XSD.dateTime)))
                if meta["season"] is not None:
                    g_ts.add((tiri, EX.lastSeason, Literal(meta["season"], datatype=XSD.string)))
                if meta["place"] is not None:
                    g_ts.add((tiri, EX.lastPlace, meta["place"]))

        self._topic_state_dirty.discard(person_id)
        self._topic_state_cache_key[person_id] = cache_key

    def get_topic_state_index(self, person_id: str) -> List[Dict[str, Any]]:
        """
        Liefert pro Topic:
          {topic_iri, episode_count, last_episode_iri, last_valid_from, last_season, last_place_qid}
        """
        self.ensure_topic_state_view(person_id)
        g_ts = self._graph(self._topic_state_view_iri(person_id))

        out: List[Dict[str, Any]] = []
        for topic in set(g_ts.subjects(EX.episodeCount, None)):
            cnt = next(g_ts.objects(topic, EX.episodeCount), None)
            last_ep = next(g_ts.objects(topic, EX.lastEpisode), None)
            last_vf = next(g_ts.objects(topic, EX.lastValidFrom), None)
            last_season = next(g_ts.objects(topic, EX.lastSeason), None)
            last_place = next(g_ts.objects(topic, EX.lastPlace), None)

            place_qid = None
            if last_place is not None:
                place_qid = str(last_place).split("/")[-1]

            out.append({
                "topic_iri": str(topic),
                "episode_count": int(cnt.toPython()) if cnt is not None else 0,
                "last_episode_iri": str(last_ep) if last_ep is not None else None,
                "last_valid_from": str(last_vf) if last_vf is not None else None,
                "last_season": str(last_season) if last_season is not None else None,
                "last_place_qid": place_qid,
            })

        return out

    # ----------------- Write Path -----------------

    def upsert_episode(self, episode_jsonld: Dict[str, Any]) -> WriteResult:
        from rdflib import Graph as RDFGraph
        from rdflib import Namespace

        eiri, triples = _episode_triples(episode_jsonld)
        giri = graph_for(episode_jsonld["valid_from"])

        # SHACL Gate (nur neue Tripel)
        shapes_path = _default_shapes_path()
        shapes_g = RDFGraph(); shapes_g.parse(shapes_path, format="turtle")
        data_g = RDFGraph()
        for s, p, o in triples:
            data_g.add((s, p, o))

        conforms, report_g, _ = shacl_validate(
            data_g, shacl_graph=shapes_g, inference='rdfs',
            abort_on_first=False, advanced=True
        )
        if not conforms:
            SH = Namespace("http://www.w3.org/ns/shacl#")
            viol: List[Dict[str, Any]] = []
            for res in report_g.subjects(RDF.type, SH.ValidationResult):
                d = {}
                for p, o in report_g.predicate_objects(res):
                    d[str(p)] = str(o)
                viol.append(d)
            brief = [
                {
                    "component": v.get("http://www.w3.org/ns/shacl#sourceConstraintComponent", ""),
                    "path": v.get("http://www.w3.org/ns/shacl#resultPath", ""),
                    "message": v.get("http://www.w3.org/ns/shacl#resultMessage", "")
                }
                for v in viol[:3]
            ]
            self._log({"event": "SHACL_REJECT", "graph": str(giri), "episode": str(eiri), "detail": viol})
            raise ValueError(f"SHACL_REJECT: {brief}")

        # UPSERT
        g = self._graph(giri)
        existing = list(g.triples((eiri, None, None)))
        for t in existing:
            g.remove(t)
        for s, p, o in triples:
            g.add((s, p, o))

        # Safety
        piri = person_iri(episode_jsonld["person_id"])
        g.add((piri, RDF.type, EX.Person))
        g.add((piri, EX.hasEpisode, eiri))

        pid = episode_jsonld["person_id"]
        self._person_version[pid] = self._person_version.get(pid, 0) + 1

        # ----------------- PERF: update topic_state view incrementally -----------------
        # Inserts sind vollständig inkrementell.
        # Updates markieren "dirty", weil korrektes decrement/last-fixup sonst komplizierter wäre.
        try:
            if existing:
                self._topic_state_dirty.add(pid)
            else:
                t = episode_jsonld.get("topic", {}) or {}
                topic_name = t.get("name")
                if topic_name:
                    toiri = topic_iri(topic_name)
                    if toiri is not None:
                        vf_xsd = to_xsd_datetime(episode_jsonld["valid_from"])
                        season = t.get("season")
                        pqid = t.get("place_qid")
                        place_uri = URIRef(f"http://www.wikidata.org/entity/{pqid}") if (pqid and pqid != "Q0") else None

                        self._update_topic_state_incremental(
                            person_id=pid,
                            topic=toiri,
                            episode=eiri,
                            valid_from_xsd=vf_xsd,
                            season=season,
                            place=place_uri,
                        )
        except Exception as e:
            self._log({
                "event": "TOPIC_STATE_UPDATE_ERROR",
                "graph": str(giri),
                "episode": str(eiri),
                "error": repr(e),
            })

        try:
            self.update_profile_from_episode(episode_jsonld)

        except Exception as e:
            self._log({
                "event": "PROFILE_UPDATE_ERROR",
                "graph": str(giri),
                "episode": str(eiri),
                "error": repr(e),
            })

        self.update_stable_facts_from_episode(episode_jsonld)
        self._save()

        wr = WriteResult(
            graph=str(giri),
            episode_iri=str(eiri),
            inserted=len(triples) + 2 - len(existing),
            deleted=len(existing),
            upsert_type="UPDATE" if existing else "INSERT",
        )
        self._log({"event": "WRITE_OK", "graph": wr.graph, "episode": wr.episode_iri, "upsert": wr.upsert_type})
        return wr

    def insert_stable_fact(self, triples: List[tuple]) -> int:
        g = self._graph(STATIC_GRAPH_IRI)
        before = len(g)
        for t in triples:
            g.add(t)
        self._save()
        self._log({"event": "WRITE_OK", "graph": str(STATIC_GRAPH_IRI), "triples": len(g) - before})
        return len(g) - before

    def update_profile_from_episode(self, cand: Dict[str, Any]) -> None:
        """
        Hebt wiederkehrende Infos über erwähnte Personen (z.B. Enkelin) aus Episoden
        in den statischen Profilgraphen (STATIC_GRAPH_IRI).
        """
        related = cand.get("related_persons") or []
        if not related:
            return

        g = self._graph(STATIC_GRAPH_IRI)
        piri = person_iri(cand["person_id"])
        eiri = episode_iri(cand["episode_id"])

        # Zielperson als Person typisieren
        g.add((piri, RDF.type, EX.Person))

        for rp in related:
            role = rp.get("role")
            if not role:
                continue

            name = rp.get("name")
            age_group = rp.get("age_group")
            interests = rp.get("interests") or []

            # Stabiler IRI für die erwähnte Person:
            # person_id + role + (name oder "anon")
            key_parts = [cand["person_id"], role]
            if name:
                key_parts.append(name.strip().lower().replace(" ", "-"))
            else:
                key_parts.append("anon")

            rel_key = "-".join(key_parts)
            rel_iri = EX[f"relative/{rel_key}"]

            # Grunddaten
            g.add((rel_iri, RDF.type, EX.Person))
            g.add((piri, EX.hasRelative, rel_iri))
            g.set((rel_iri, EX.relativeRole, Literal(role, datatype=XSD.string)))

            if name:
                g.set((rel_iri, EX.name, Literal(name, datatype=XSD.string)))
            if age_group:
                g.set((rel_iri, EX.ageGroup, Literal(age_group, datatype=XSD.string)))

            # Interessen
            for label in interests:
                norm = label.strip()
                if not norm:
                    continue
                interest_iri = EX[f"interest/{norm.lower().replace(' ', '-')}"]
                g.add((interest_iri, RDF.type, EX.Interest))
                g.set((interest_iri, EX.label, Literal(norm, datatype=XSD.string)))
                g.add((rel_iri, EX.hasInterest, interest_iri))

            # Evidenzzähler pro Relative (wie oft erwähnt)
            count_prop = EX.evidenceCount
            current_vals = list(g.objects(rel_iri, count_prop))
            if current_vals:
                try:
                    new_val = int(str(current_vals[0])) + 1
                except Exception:
                    new_val = 1
                g.remove((rel_iri, count_prop, None))
            else:
                new_val = 1
            g.add((rel_iri, count_prop, Literal(new_val, datatype=XSD.integer)))

            # Provenienz: aus welcher Episode stammt diese Aussage
            g.add((rel_iri, EX.statedInEpisode, eiri))

    def restrictions(self, pid):
        g = self._graph(STATIC_GRAPH_IRI)
        return json.loads(str(g.value(person_iri(pid), EX.activeRestrictions) or "[]"))

    def _clear_preference(self, g, person, label, keep=None):
        for node in list(g.objects(person, EX.hasStableFact)):
            if (node != keep and str(g.value(node, EX.factType)) == "preference"
                    and str(g.value(node, EX.label)) == label):
                g.remove((person, EX.hasStableFact, node))
                g.remove((node, None, None))

    def update_stable_facts_from_episode(self, cand: Dict[str, Any]) -> None:
        """
        Aggregiert wiederkehrende 'stabile Fakten' (Präferenzen, Gewohnheiten, Fähigkeiten ...)
        aus einer Episode in den statischen Profilgraphen (STATIC_GRAPH_IRI).
        """
        from ...kg_pipeline.preferences import transition
        event = cand.get("preference_event")
        if event:
            pid = cand["person_id"]
            g = self._graph(STATIC_GRAPH_IRI)
            person = person_iri(pid)
            blocks = transition(self.restrictions(pid), event, cand["valid_from"], cand["episode_id"])
            g.remove((person, EX.activeRestrictions, None))
            if blocks:
                g.add((person, EX.activeRestrictions, Literal(json.dumps(blocks))))
            if event[0] == "delete":
                self._clear_preference(g, person, event[1])
        facts = cand.get("stable_facts") or []
        if not facts:
            return

        g = self._graph(STATIC_GRAPH_IRI)
        piri = person_iri(cand["person_id"])
        eiri = episode_iri(cand["episode_id"])

        g.add((piri, RDF.type, EX.Person))

        for f in facts:
            fact_type = (f.get("fact_type") or "").strip()
            category = (f.get("category") or "misc").strip()
            label = (f.get("label") or "").strip()
            value = (f.get("value") or "").strip()
            certainty = f.get("certainty")

            if not fact_type or not label:
                continue

            # Stabiler Schlüssel:
            key_parts = [
                cand["person_id"],
                fact_type,
                category,
                slug(label),
            ]
            if value:
                key_parts.append(slug(value))

            fact_key = "-".join(key_parts)
            fact_iri = EX[f"fact/{fact_key}"]

            if fact_type == "preference":
                self._clear_preference(g, piri, label, keep=fact_iri)
                if (fact_iri, EX.statedInEpisode, eiri) in g:
                    continue

            # Grundtyp
            g.add((fact_iri, RDF.type, EX.StableFact))
            g.add((piri, EX.hasStableFact, fact_iri))

            # Spezifischer Typ nach fact_type
            if fact_type == "preference":
                g.add((fact_iri, RDF.type, EX.Preference))
            elif fact_type == "habit":
                g.add((fact_iri, RDF.type, EX.Habit))
            elif fact_type == "ability":
                g.add((fact_iri, RDF.type, EX.Ability))
            elif fact_type == "health_note":
                g.add((fact_iri, RDF.type, EX.HealthNote))

            # Label, Kategorie, Wert
            g.set((fact_iri, EX.factType, Literal(fact_type, datatype=XSD.string)))
            g.set((fact_iri, EX.category, Literal(category, datatype=XSD.string)))
            g.set((fact_iri, EX.label, Literal(label, datatype=XSD.string)))
            if value:
                g.set((fact_iri, EX.value, Literal(value, datatype=XSD.string)))

            # Evidenzzähler
            count_prop = EX.evidenceCount
            current_vals = list(g.objects(fact_iri, count_prop))
            if current_vals:
                try:
                    new_val = int(str(current_vals[0])) + 1
                except Exception:
                    new_val = 1
                g.remove((fact_iri, count_prop, None))
            else:
                new_val = 1
            g.add((fact_iri, count_prop, Literal(new_val, datatype=XSD.integer)))

            if certainty is not None:
                cert_prop = EX.meanCertainty
                prev_vals = list(g.objects(fact_iri, cert_prop))
                if prev_vals:
                    try:
                        prev = float(str(prev_vals[0]))
                        mean = (prev * (new_val - 1) + float(certainty)) / new_val
                    except Exception:
                        mean = float(certainty)
                    g.remove((fact_iri, cert_prop, None))
                else:
                    mean = float(certainty)
                g.add((fact_iri, cert_prop, Literal(mean, datatype=XSD.decimal)))

            # Provenienz
            g.add((fact_iri, EX.statedInEpisode, eiri))

    def upsert_person_profile(
        self,
        person_id: str,
        *,
        birth_date: Optional[str] = None,
        home_qid: Optional[str] = None,
        works_as: Optional[str] = None,
        living_situation: Optional[str] = None,
        has_pet: Optional[bool] = None,
        favorite_season: Optional[str] = None,
    ) -> int:
        g = self._graph(STATIC_GRAPH_IRI)
        piri = person_iri(person_id)
        inserted = 0

        if (piri, RDF.type, EX.Person) not in g:
            g.add((piri, RDF.type, EX.Person))
            inserted += 1

        if birth_date is not None:
            g.remove((piri, EX.birthDate, None))
            if birth_date != "":
                g.add((piri, EX.birthDate, Literal(birth_date, datatype=XSD.date)))
                inserted += 1

        if home_qid is not None:
            g.remove((piri, EX.homePlace, None))
            if home_qid not in ("", "Q0"):
                g.add((piri, EX.homePlace, URIRef(f"http://www.wikidata.org/entity/{home_qid}")))
                inserted += 1

        if works_as is not None:
            g.remove((piri, EX.worksAs, None))
            if works_as != "":
                g.add((piri, EX.worksAs, Literal(works_as, datatype=XSD.string)))
                inserted += 1

        if living_situation is not None:
            g.remove((piri, EX.livingSituation, None))
            if living_situation != "":
                g.add((piri, EX.livingSituation, Literal(living_situation, datatype=XSD.string)))
                inserted += 1

        if has_pet is not None:
            g.remove((piri, EX.hasPet, None))
            g.add((piri, EX.hasPet, Literal(bool(has_pet), datatype=XSD.boolean)))
            inserted += 1

        if favorite_season is not None:
            g.remove((piri, EX.favoriteSeason, None))
            if favorite_season != "":
                g.add((piri, EX.favoriteSeason, Literal(favorite_season, datatype=XSD.string)))
                inserted += 1

        self._save()
        self._log({"event": "PROFILE_UPSERT", "person_id": person_id, "inserted": inserted})
        return inserted

    def get_person_profile(self, person_id: str) -> Dict[str, Any]:
        g = self._graph(STATIC_GRAPH_IRI)
        piri = person_iri(person_id)
        prof: Dict[str, Any] = {}

        def _first(pred):
            return next(g.objects(piri, pred), None)

        bd = _first(EX.birthDate)
        if bd:
            prof["birth_date"] = str(bd)

        hp = _first(EX.homePlace)
        if hp:
            prof["home_place"] = str(hp)

        wa = _first(EX.worksAs)
        if wa:
            prof["works_as"] = str(wa)

        ls = _first(EX.livingSituation)
        if ls:
            prof["living_situation"] = str(ls)

        pet = _first(EX.hasPet)
        if pet is not None:
            prof["has_pet"] = bool(pet.toPython())

        fs = _first(EX.favoriteSeason)
        if fs:
            prof["favorite_season"] = str(fs)

        relatives: List[Dict[str, Any]] = []
        for rel in g.objects(piri, EX.hasRelative):
            rel_entry: Dict[str, Any] = {}

            role = next(g.objects(rel, EX.relativeRole), None)
            name = next(g.objects(rel, EX.name), None)
            age_group = next(g.objects(rel, EX.ageGroup), None)
            ev = next(g.objects(rel, EX.evidenceCount), None)

            if role:
                rel_entry["role"] = str(role)
            if name:
                rel_entry["name"] = str(name)
            if age_group:
                rel_entry["age_group"] = str(age_group)
            if ev is not None:
                try:
                    rel_entry["evidence_count"] = int(str(ev))
                except Exception:
                    rel_entry["evidence_count"] = str(ev)

            interests: List[str] = []
            for interest in g.objects(rel, EX.hasInterest):
                label = next(g.objects(interest, EX.label), None)
                if label:
                    interests.append(str(label))
            if interests:
                rel_entry["interests"] = interests

            if rel_entry.get("evidence_count", 1) >= 1:
                relatives.append(rel_entry)

        if relatives:
            prof["relatives"] = relatives

        stable_facts: List[Dict[str, Any]] = []
        for fact in g.objects(piri, EX.hasStableFact):
            fact_entry: Dict[str, Any] = {}

            ftype = next(g.objects(fact, EX.factType), None)
            cat = next(g.objects(fact, EX.category), None)
            label = next(g.objects(fact, EX.label), None)
            val = next(g.objects(fact, EX.value), None)
            ev = next(g.objects(fact, EX.evidenceCount), None)
            meanC = next(g.objects(fact, EX.meanCertainty), None)

            if ftype:
                fact_entry["fact_type"] = str(ftype)
            if cat:
                fact_entry["category"] = str(cat)
            if label:
                fact_entry["label"] = str(label)
            if val:
                fact_entry["value"] = str(val)
            if ev is not None:
                try:
                    fact_entry["evidence_count"] = int(str(ev))
                except Exception:
                    fact_entry["evidence_count"] = str(ev)
            if meanC is not None:
                try:
                    fact_entry["mean_certainty"] = float(str(meanC))
                except Exception:
                    fact_entry["mean_certainty"] = str(meanC)

            if fact_entry:
                stable_facts.append(fact_entry)

        if stable_facts:
            prof["stable_facts"] = stable_facts

        return prof

    # ----------------- Views / Read APIs -----------------

    def _episodes_for_person(
        self,
        person_id: str,
        *,
        include_static: bool = False,
        include_views: bool = False,
    ) -> Iterable[Tuple[URIRef, Graph]]:
        piri = person_iri(person_id)

        seen: set[URIRef] = set()

        # PERF: direkt über quads iterieren => liefert auch den Context (Graph) zurück
        for _, _, ep, ctx in self.cg.quads((piri, EX.hasEpisode, None, None)):
            giri = ctx.identifier
            giri_str = str(giri)

            # Views optional ausblenden
            if not include_views and giri_str.startswith("urn:kg:view:"):
                continue

            # Archiv/static optional ausblenden
            if not include_static and giri == STATIC_GRAPH_IRI:
                continue

            # Duplikate vermeiden (falls ein ep in mehreren Graphs hängen sollte)
            if ep in seen:
                continue
            seen.add(ep)

            yield ep, self._graph(giri)

    def ensure_preferences_view(
        self,
        person_id: str,
        *,
        half_life_days: int = 180,
        top_k: Optional[int] = None,
    ) -> None:
        from datetime import datetime, timezone
        from math import log, exp

        ver = self._person_version.get(person_id, 0)
        cache_key = (ver, half_life_days, top_k)
        if self._prefs_cache_key.get(person_id) == cache_key:
            return

        v_pref = URIRef(f"urn:kg:view:preferences:{person_id}")
        g_pref = self._graph(v_pref)
        g_pref.remove((None, None, None))

        rows: list[tuple[str, datetime, float]] = []

        # PERF: statt contexts scannen -> _episodes_for_person (quads-basiert)
        for ep, g in self._episodes_for_person(person_id, include_static=False, include_views=False):
            topic = next(g.objects(ep, EX.aboutTopic), None)
            if not topic:
                continue

            vf = next(g.objects(ep, EX.validFrom), None)
            if not vf:
                continue

            lvl = next(g.objects(ep, EX.level), None)
            cnf = next(g.objects(ep, EX.confidence), None)

            base = (float(lvl) if lvl is not None else 0.0) + 0.2 * (float(cnf) if cnf is not None else 0.0)

            ts = str(vf).replace("Z", "+00:00")
            try:
                dt = datetime.fromisoformat(ts)
            except Exception:
                continue

            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            else:
                dt = dt.astimezone(timezone.utc)

            rows.append((str(topic), dt, base))

        if not rows:
            self._save()
            self._log({"event": "VIEW_UPDATE", "person_id": person_id, "views": ["preferences"]})
            self._prefs_cache_key[person_id] = cache_key
            return

        latest_dt = max(dt for _, dt, _ in rows)
        tau = (half_life_days / log(2.0)) * 86400.0

        totals: Dict[str, float] = {}
        for topic_str, dt, base in rows:
            age_sec = max(0.0, (latest_dt - dt).total_seconds())
            decay = exp(-age_sec / tau)
            sc = base * decay
            totals[topic_str] = totals.get(topic_str, 0.0) + sc

        top = sorted(totals.items(), key=lambda kv: kv[1], reverse=True)
        if top_k is not None:
            top = top[:top_k]

        for t, sc in top:
            g_pref.add((URIRef(t), EX.confidence, Literal(Decimal(str(sc)), datatype=XSD.decimal)))

        self._save()
        self._log({"event": "VIEW_UPDATE", "person_id": person_id, "views": ["preferences"]})
        self._prefs_cache_key[person_id] = cache_key

    def ensure_views(self, person_id: str, *, window_days: int = 14, top_k: int = 5, last_n: int = 3) -> None:
        from datetime import datetime, timezone, timedelta
        from collections import defaultdict

        now = datetime.now(timezone.utc)
        if self.views_now_bucket_seconds > 0:
            now_bucket = int(now.timestamp() // self.views_now_bucket_seconds)
        else:
            now_bucket = None

        ver = self._person_version.get(person_id, 0)
        cache_key = (ver, window_days, top_k, last_n, now_bucket)
        if self._views_cache_key.get(person_id) == cache_key:
            return

        v_recent = URIRef(f"urn:kg:view:recent_only:{person_id}")
        v_trend = URIRef(f"urn:kg:view:topic_trend:{person_id}")
        v_top = URIRef(f"urn:kg:view:top_preferences:{person_id}")

        g_recent = self._graph(v_recent); g_recent.remove((None, None, None))
        g_trend = self._graph(v_trend); g_trend.remove((None, None, None))
        g_top = self._graph(v_top); g_top.remove((None, None, None))

        episodes: List[Tuple[URIRef, Graph, Dict[str, Any]]] = []

        # PERF: quads-basiert
        for ep, g in self._episodes_for_person(person_id, include_static=False, include_views=False):
            vf = next(g.objects(ep, EX.validFrom), None)
            if not vf:
                continue

            topic = next(g.objects(ep, EX.aboutTopic), None)
            season = next(g.objects(ep, EX.season), None)
            place = next(g.objects(ep, EX.place), None)
            level = next(g.objects(ep, EX.level), None)
            trend = next(g.objects(ep, EX.trend), None)
            conf = next(g.objects(ep, EX.confidence), None)

            vf_str = str(vf)

            episodes.append((ep, g, {
                "valid_from": vf_str,
                "topic": str(topic) if topic else None,
                "season": str(season) if season else None,
                "place": str(place) if place else None,
                "level": float(level) if level is not None else None,
                "trend": float(trend) if trend is not None else 0.0,
                "confidence": float(conf) if conf is not None else 0.0
            }))

        # Recent
        window = timedelta(days=window_days)
        for ep, _, d in episodes:
            ts = datetime.fromisoformat(d["valid_from"].replace("Z", "+00:00")).astimezone(timezone.utc)
            if (now - ts) <= window:
                g_recent.add((ep, RDF.type, EX.Episode))
                if d["topic"]:
                    g_recent.add((ep, EX.aboutTopic, URIRef(d["topic"])))

        # Trend (letzte n je Topic)
        eps_sorted = sorted(episodes, key=lambda r: r[2]["valid_from"], reverse=True)
        by_topic: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for _, _, d in eps_sorted:
            if d["topic"]:
                by_topic[d["topic"]].append(d)

        for t, lst in by_topic.items():
            for d in lst[:last_n]:
                g_trend.add((URIRef(t), EX.hasEpisode, URIRef(f"urn:kg:episode_at:{d['valid_from']}")))

        # Top-Preferences
        def score(d): return (d["level"] or 0.0) + 0.5 * (d["trend"] or 0.0) + 0.2 * (d["confidence"] or 0.0)
        totals: Dict[str, float] = {}
        for _, _, d in episodes:
            if d["topic"]:
                totals[d["topic"]] = totals.get(d["topic"], 0.0) + score(d)

        top = sorted(totals.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        for t, sc in top:
            g_top.add((URIRef(t), EX.confidence, Literal(Decimal(str(sc)), datatype=XSD.decimal)))

        # Preferences-View (zeitgewichtete Präferenzen)
        self.ensure_preferences_view(person_id, half_life_days=60, top_k=None)

        self._save()
        self._log({"event": "VIEW_UPDATE", "person_id": person_id,
                   "views": ["recent_only", "topic_trend", "top_preferences", "preferences"]})

        self._views_cache_key[person_id] = cache_key

    def get_recent_topics(self, person_id: str, W: int, k: int) -> List[Dict[str, Any]]:
        self.ensure_views(person_id, window_days=W)
        v_recent = self._graph(URIRef(f"urn:kg:view:recent_only:{person_id}"))
        topics = set(v_recent.objects(None, EX.aboutTopic))
        return [{"topic": str(t)} for t in list(topics)[:k]]

    def get_memory_anchor(self, person_id: str, place_qid: str, season: Optional[str] = None) -> Optional[Dict[str, Any]]:
        piri = person_iri(person_id)
        best = None
        for ctx in set(self.cg.contexts()):
            g = self._graph(ctx.identifier)
            if (piri, None, None) not in g:
                continue
            for ep in g.objects(piri, EX.hasEpisode):
                pl = next(g.objects(ep, EX.place), None)
                if pl and str(pl).endswith(f"/{place_qid}"):
                    if season:
                        sea = next(g.objects(ep, EX.season), None)
                        if not sea or str(sea) != season:
                            continue
                    vf = next(g.objects(ep, EX.validFrom), None)
                    if not vf:
                        continue
                    ts = str(vf)
                    if (best is None) or (ts > best["valid_from"]):
                        best = {"episode": str(ep), "valid_from": ts}
        return best

    def get_activity_ideas(self, person_id: str, season_now: Optional[str], k: int) -> List[Dict[str, Any]]:
        piri = person_iri(person_id)
        ACTIVITY_TOPIC = str(topic_iri("activity"))
        ideas: List[Tuple[str, float]] = []
        for ctx in set(self.cg.contexts()):
            g = self._graph(ctx.identifier)
            if (piri, None, None) not in g:
                continue
            for ep in g.objects(piri, EX.hasEpisode):
                topic = next(g.objects(ep, EX.aboutTopic), None)
                if not topic or str(topic) != ACTIVITY_TOPIC:
                    continue
                sea = next(g.objects(ep, EX.season), None)
                if season_now and sea and str(sea) != season_now:
                    continue
                level = next(g.objects(ep, EX.level), None)
                conf = next(g.objects(ep, EX.confidence), None)
                sc = (float(level) if level else 0.0) + 0.2 * (float(conf) if conf else 0.0)
                ideas.append((str(topic), sc))

        ideas.sort(key=lambda x: x[1], reverse=True)
        seen, out = set(), []
        for t, sc in ideas:
            if t in seen:
                continue
            seen.add(t)
            out.append({"topic": t, "score": sc})
            if len(out) >= k:
                break
        return out
