"""Evaluate live extraction on chronological LoCoMo turns. No robot, QA or user DB."""

import argparse, json, os, sys, time
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "memory"))
from longterm import personal, model
from longterm.adapter import sessions


def metrics(rows):
    records = [r for row in rows for r in row["records"]]
    return dict(
        turns=len(rows),
        calls=sum(bool(x.get("called")) for x in rows),
        raw=sum(len(x.get("raw", [])) for x in rows),
        records=len(records),
        with_memory=sum(bool(x["records"]) for x in rows),
        kinds=Counter(r["kind"] for r in records),
        fields={
            k: sum(bool(r.get(k)) for r in records)
            for k in ["time_text", "location", "participants"]
        },
        negatives=sum(r["negative"] for r in records),
        third_party=sum(
            r["subject"] != x["turn"]["speaker_id"] for x in rows for r in x["records"]
        ),
        multi_event=sum(
            sum(r["kind"] == "episode" for r in x["records"]) >= 2 for x in rows
        ),
        guard_rejected=(
            sum(len(x.get("rejected", [])) for x in rows)
            if any("passed" in x for x in rows)
            else None
        ),
        rejected=Counter(
            item["reason"] for x in rows for item in x.get("rejected", [])
        ),
        errors=sum(bool(x.get("error")) for x in rows),
        fallbacks=sum(bool(x.get("fallback")) for x in rows),
        truncated=sum("done_reason='length'" in x.get("fallback", "") for x in rows),
        seconds_per_turn=round(sum(x["seconds"] for x in rows) / len(rows), 3),
    )


def sample(data, conversation, session, n, ids):
    for s in data:
        if conversation and s["sample_id"] != conversation:
            continue
        for seq in sessions(s["conversation"]):
            if session and seq[0]["session_id"] != session:
                continue
            for i, t in enumerate(seq):
                if ids and t["dia_id"] not in ids:
                    continue
                yield s["sample_id"], t, seq[max(0, i - model.HISTORY_SIZE) : i]
                n -= 1
                if not n:
                    return


def examples(rows):
    seen = set()
    for x in rows:
        t = x["turn"]
        records = x["records"]
        flags = []
        if sum(r["kind"] == "episode" for r in records) > 1:
            flags.append("multiple events")
        if any(r["negative"] for r in records):
            flags.append("negation")
        if any(
            r["relation"]
            in ("child", "spouse", "parent", "sibling", "friend", "colleague")
            for r in records
        ):
            flags.append("relationship")
        for r in records:
            if r["subject"] != t["speaker_id"]:
                flags.append("third party")
                if r["subject"].casefold() not in t["text"].casefold():
                    flags.append("possible coreference")
            if r["value"].casefold() not in t["text"].casefold():
                flags.append("review nonliteral value")
        if x.get("rejected"):
            flags.append("rejected")
        for flag in flags:
            if flag in seen:
                continue
            seen.add(flag)
            print(
                flag,
                x["scope"],
                t["dia_id"],
                t["text"],
                records if flag != "rejected" else x["rejected"][:1],
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=os.environ.get("LOCOMO_DATA", "Aelos-memory/locomo10.json"),
    )
    parser.add_argument("--conversation")
    parser.add_argument("--session", help="session_1 or 1")
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("-n", "--limit", type=int, default=35)
    parser.add_argument("--out", type=Path, default=Path("locomo-extraction.jsonl"))
    parser.add_argument("--baseline", type=Path, help="Previous run on identical turns")
    parser.add_argument("--suite46", action="store_true")
    parser.add_argument(
        "--replay",
        type=Path,
        help="Reapply guards to saved raw outputs. Reuse original timing.",
    )
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("limit must be positive")
    if args.session and args.session.isdigit():
        args.session = "session_" + args.session
    if not args.data.is_file():
        parser.error("Set --data to locomo10.json or set LOCOMO_DATA")
    turns = list(
        sample(
            json.loads(args.data.read_text()),
            args.conversation,
            args.session,
            args.limit,
            args.ids,
        )
    )
    if args.suite46:
        dataset = json.loads(args.data.read_text())
        turns = list(sample(dataset, "conv-26", None, 35, None))
        for scope, ids in {
            "conv-41": "D22:7 D24:1 D13:24 D17:9",
            "conv-48": "D22:29 D15:25 D7:5",
            "conv-47": "D21:16 D1:26",
            "conv-50": "D22:1 D30:2",
        }.items():
            turns.extend(sample(dataset, scope, None, 11, ids.split()))
        assert len(turns) == 46
    if not turns:
        parser.error("no matching turns")
    if args.baseline:
        old = [json.loads(line) for line in args.baseline.read_text().splitlines()]
        if [(x["scope"], x["turn"]) for x in old] != [(s, t) for s, t, _ in turns]:
            parser.error("baseline turn mismatch")
        print("before", json.dumps(metrics(old), ensure_ascii=False))
    if args.replay:
        from unittest.mock import patch

        cached = list(map(json.loads, args.replay.read_text().splitlines()))
        if [(r["scope"], r["turn"]) for r in cached] != [(s, t) for s, t, _ in turns]:
            parser.error("replay turn mismatch")
    rows = []
    with args.out.open("x", encoding="utf8") as f:
        for scope, t, h in turns:
            start = time.monotonic()
            row = dict(
                scope=scope,
                turn=t,
                model=model.MODEL,
                mode=os.getenv("EXTRACTION_MODE", "single"),
                think=os.getenv("EXTRACTION_THINK", "0"),
            )
            if args.replay:
                saved = cached[len(rows)]
                row.update(
                    {key: saved[key] for key in ("model", "mode", "think", "seconds")}
                )
                if "raw" in saved:
                    with patch.object(model, "extract", return_value=saved["raw"]):
                        row["records"] = personal.extract(t, h, audit=row)
                elif saved.get("fallback") or saved.get("skipped"):
                    row = saved
                else:
                    raise ValueError("missing raw output")
            else:
                records = personal.extract(t, h, audit=row)
                row.update(seconds=time.monotonic() - start, records=records)
            assert all(r["quote"] and r["quote"] in t["text"] for r in row["records"])
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), file=f, flush=True)
    print("after", json.dumps(metrics(rows), ensure_ascii=False))
    examples(rows)
    if any(x.get("called") for x in rows) and not any(
        x.get("called") and not x.get("fallback") for x in rows
    ):
        sys.exit("No successful model call. Check selection and Ollama.")


if __name__ == "__main__":
    main()
