import sys, json
from .adapter import sessions
from .personal import extract
from itertools import islice

if __name__ == "__main__":
    from .model import HISTORY_SIZE

    with open(sys.argv[1]) as f:
        sample = json.load(f)[0]
    with open(sys.argv[2], "w") as out:
        for turns in islice(sessions(sample["conversation"]), 2):
            for i, t in enumerate(turns):
                try:
                    row = dict(records=extract(t, turns[max(0, i - HISTORY_SIZE) : i]))
                except Exception as e:
                    row = dict(error=str(e))
                print(
                    json.dumps(
                        dict(scope_id=sample["sample_id"], turn=t, **row),
                        ensure_ascii=False,
                    ),
                    file=out,
                    flush=True,
                )
