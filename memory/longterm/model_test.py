"""Replay logged candidates through the same admission path. Retry only failed calls."""

import json, sys
from pathlib import Path
from .store import Memory
from .accept import dump, save, counts
from .personal import extract
from .read import answer


def main(folder):
    folder = Path(folder)
    path = folder / "qwen.sqlite"
    if path.exists():
        raise FileExistsError(path)
    with (folder / "model.jsonl").open() as f:
        rows = list(map(json.loads, f))
    cache = {(r["scope_id"], r["turn"]["dia_id"]): r for r in rows}
    assert len(cache) == len(rows)

    def logged(t, history):
        r = cache[(s, t["dia_id"])]
        assert t == r["turn"]
        if "error" in r:
            raise ValueError(r["error"])
        return r["records"]

    logged.model_output = True
    m = Memory(path, logged)
    failed = []
    with (folder / "model_writes.jsonl").open("w") as log:
        for r in rows:
            s = r["scope_id"]
            t = r["turn"]
            out = m.ingest_turn(s, t)
            print(dump(dict(scope_id=s, dia_id=t["dia_id"], **out)), file=log)
            if out["state"] == "failed":
                failed.append((s, t))
        m.extractor = extract
        for s, t in failed:
            out = m.ingest_turn(s, t, retry=True)
            print(
                dump(dict(scope_id=s, dia_id=t["dia_id"], retry=True, **out)), file=log
            )
    m.close()
    m = Memory(path, readonly=True)
    s = rows[0]["scope_id"]
    tests = []
    for q in [
        "When did Caroline go to the LGBTQ support group?",
        "When did Melanie paint a sunrise?",
        "What two activities did Melanie mention across sessions involving a lake sunrise and a charity race?",
    ]:
        b = m.retrieve(s, q, fallback=False)
        tests.append(dict(question=q, **b, **answer(q, b, "qwen")))
    save(folder / "qwen_checks.json", tests)
    print(counts(m, s))
    m.close()


if __name__ == "__main__":
    main(sys.argv[1])
