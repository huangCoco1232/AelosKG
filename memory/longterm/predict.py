"""Generate independently on an already frozen, complete sample."""

from .accept import Memory, run_question, digest, dump
from .adapter import sessions
import sys, json
from pathlib import Path

if __name__ == "__main__":
    data, out, limit = sys.argv[1:4]
    out = Path(out)
    m = Memory(out / "memory.sqlite", readonly=True)
    with (out / "qwen_predictions.jsonl").open("x") as log:
        for sample in json.load(open(data))[: int(limit)]:
            s = sample["sample_id"]
            old = digest(m, s)
            assert len(m.rows(s, "turns")) == sum(
                map(len, sessions(sample["conversation"]))
            )
            for i, qa in enumerate(sample["qa"], 1):
                row = run_question(m, s, qa["question"], "qwen")
                print(dump(dict(number=i, **row)), file=log, flush=True)
            assert old == digest(m, s)
    m.close()
