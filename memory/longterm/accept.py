"""Reproducible text acceptance; scoring is intentionally in a separate module."""

import hashlib, subprocess, sys, json
from collections import Counter
from pathlib import Path
from itertools import islice
from . import Memory, answer
from .store import TABLES
from .adapter import sessions
from .tests import fixture, verify


def dump(o):
    return json.dumps(o, ensure_ascii=False, sort_keys=True)


def save(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2))


def counts(m, s):
    return {k: len(m.rows(s, k)) for k in TABLES}


def run_question(m, s, q, backend="extractive", fallback=True):
    b = m.retrieve(s, q, fallback=fallback)
    try:
        out = answer(q, b, backend)
    except Exception as e:
        out = dict(answer="Unknown", citations=[], error=str(e))
    return dict(sample_id=s, question=q, **b, **out)


def probe(m, s):
    return run_question(
        m, s, "What career is Caroline keen on in mental health?", fallback=False
    )


def snapshot(path, samples):
    m = Memory(path, readonly=True)
    assert not m.windows
    before = probe(m, samples[0]["sample_id"])
    m.close()
    return before


def digest(m, s):
    h = hashlib.sha256()
    for k in TABLES:
        for x in m.rows(s, k):
            h.update(dump(x).encode())
    return h.hexdigest()


def audit(m, s, ts):
    raw = {x["dia_id"]: x for x in ts}
    db = m.rows(s, "turns")
    assert len(ts) == len(db) == len(raw)
    for row in db:
        t = raw[row["dia_id"]]
        assert row["speaker_id"] == "person:" + t["speaker_id"].casefold()
        assert all(row[k] == t[k] for k in ("session_id", "recorded_at", "text"))
    ids = {
        (kind, x[kind + "_id"])
        for kind in ["fact", "episode"]
        for x in m.rows(s, kind + "s")
    }
    sources = m.rows(s, "evidence")
    assert ids == {(e["memory_type"], e["memory_id"]) for e in sources}
    assert all(e["quote"] in raw[e["dia_id"]]["text"] for e in sources)
    assert not m.db.execute("PRAGMA foreign_key_check").fetchall()
    return dict(
        counts=counts(m, s),
        speakers=Counter(t["speaker_id"] for t in ts),
        states=Counter(t["state"] for t in db),
    )


def replay(data, out, backend="extractive", strict=False):
    def check(ok, label):
        if not ok:
            if strict:
                raise AssertionError(label)
            print("WARNING: " + label, file=sys.stderr)

    out.mkdir(exist_ok=True, parents=True)
    path = out / "memory.sqlite"
    if path.exists():
        raise FileExistsError("Choose a new results directory")
    if backend not in ("model", "extractive", "qwen"):
        raise ValueError("unknown backend")
    samples = json.loads(data.read_text())
    first = samples[0]
    s = first["sample_id"]
    pilot = list(islice(sessions(first["conversation"]), 2))
    m = Memory(path, extractor="qwen") if backend == "model" else Memory(path)
    with (out / "pilot.jsonl").open("w") as f:
        for ts in pilot:
            for t in ts:
                result = m.ingest_turn(s, t)
                print(dump(dict(turn=t, **result)), file=f)
                if result["state"] == "failed":
                    result = m.ingest_turn(s, t, retry=True)
                    print(dump(dict(turn=t, retry=True, **result)), file=f)
    p = probe(m, s)
    check("D1:11" in p["citations"] and p["graph_hits"], "pilot D1:11")
    m.end_session(s)
    c = counts(m, s)
    old = digest(m, s)
    m.close()
    after = json.loads(
        subprocess.check_output(
            [sys.executable, "-m", "longterm.accept", "restart", str(data), str(path)]
        )
    )
    assert p == after
    m = Memory(path, extractor="qwen") if backend == "model" else Memory(path)
    for ts in pilot:
        for t in ts:
            assert m.ingest_turn(s, t)["state"] == "skipped"
    assert counts(m, s) == c and old == digest(m, s)
    save(
        out / "restart.json",
        dict(before=p, after=after, counts_before=c, counts_after=counts(m, s)),
    )
    m.close()
    ex = out / "example.sqlite"
    m = Memory(ex)
    fixture(m)
    m.close()
    m = Memory(ex, readonly=True)
    save(out / "F08.json", verify(m))
    m.close()
    metrics = {}
    for ix, x in enumerate(samples):
        scope = x["sample_id"]
        seq = list(sessions(x["conversation"]))
        ts = sum(seq, [])
        m = Memory(path, extractor="qwen") if backend == "model" else Memory(path)
        with (out / "writes.jsonl").open("a") as log:
            for t in ts:
                result = m.ingest_turn(scope, t)
                print(
                    dump(dict(sample_id=scope, dia_id=t["dia_id"], **result)), file=log
                )
                if result["state"] == "failed":
                    result = m.ingest_turn(scope, t, retry=True)
                    print(
                        dump(
                            dict(
                                sample_id=scope,
                                dia_id=t["dia_id"],
                                retry=True,
                                **result
                            )
                        ),
                        file=log,
                    )
        metrics[scope] = audit(m, scope, ts)
        metrics[scope].update(sessions=len(seq), questions=len(x["qa"]))
        if ix == 1:
            for sample in samples[:2]:
                k = sample["sample_id"]
                assert (
                    m.rows(k, "turns", "dia_id=?", "D1:1")[0]["text"]
                    == sample["conversation"]["session_1"][0]["text"]
                )
            assert "person:caroline" not in m.graph(scope)
            assert m.graph(scope) is not m.graph(s)
            for k in (s, scope):
                assert m.graph(k).graph["scope_id"] == k
                assert all(d["scope_id"] == k for _, d in m.graph(k).nodes(data=True))
        frozen = digest(m, scope)
        m.close()
        m = Memory(path, readonly=True)
        allowed = {t["dia_id"]: t for t in ts}
        with (out / "predictions.jsonl").open("a") as log:
            for i, qa in enumerate(x["qa"], 1):
                row = run_question(
                    m, scope, qa["question"], "qwen" if backend == "model" else backend
                )
                for e in row["evidence"]:
                    assert (
                        e["text"] == allowed[e["dia_id"]]["text"]
                        and e["speaker"] == allowed[e["dia_id"]]["speaker_id"]
                    )
                    assert all(mem["scope_id"] == scope for mem in e["memories"])
                assert set(row["citations"]) <= {e["dia_id"] for e in row["evidence"]}
                print(dump(dict(number=i, **row)), file=log)
        assert frozen == digest(m, scope)
        metrics[scope]["business_sha256"] = frozen
        if ix == 0:
            checks = [
                run_question(m, scope, q, fallback=False)
                for q in [
                    "What career is Caroline keen on in mental health?",
                    "When did Caroline attend the LGBTQ support group?",
                    "Which two activities did Melanie mention across sessions involving a lake sunrise and a charity race?",
                ]
            ]
            save(out / "checks.json", checks)
            check(
                all((x["graph_hits"] for x in checks)),
                "all((x['graph_hits'] for x in checks))",
            )
            check(
                "D1:11" in checks[0]["citations"]
                and "counseling" in checks[0]["answer"],
                "'D1:11' in checks[0]['citations'] and 'counseling' in checks[0]['answer']",
            )
            check(
                checks[1]["answer"] == "2023-05-07"
                and checks[1]["citations"] == ["D1:3"],
                "checks[1]['answer'] == '2023-05-07' and checks[1]['citations'] == ['D1:3']",
            )
            check(
                set(checks[2]["citations"]) == {"D1:14", "D2:1"},
                "set(checks[2]['citations']) == {'D1:14', 'D2:1'}",
            )
        m.close()
        print(scope, metrics[scope], flush=True)
        save(out / "metrics.json", metrics)
    save(
        out / "manifest.json",
        dict(
            dataset_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
            backend=backend,
            extractor="qwen" if backend == "model" else "rules",
            db_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        ),
    )


if __name__ == "__main__":
    mode, data, target = sys.argv[1:4]
    if mode == "restart":
        print(dump(snapshot(Path(target), json.loads(Path(data).read_text()))))
    else:
        replay(Path(data), Path(target), mode, strict="--strict" in sys.argv)
