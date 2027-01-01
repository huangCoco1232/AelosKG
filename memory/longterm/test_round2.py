import json
from threading import Lock
from unittest.mock import patch
import pytest
from . import model, personal, model_test
from .extract import rejection, span, mentioned, time_of
from .test_slm import turn, rec
from .store import Memory


def test_modalities(monkeypatch):
    monkeypatch.setenv("EXTRACTION_MODE", "single")
    monkeypatch.setenv("EXTRACTION_THINK", "1")
    t = turn("I might move.")
    with patch.object(
        model,
        "call",
        return_value=dict(records=[rec(t, modality=m) for m in model.MOD["enum"]]),
    ) as call:
        result = model.extract(t, [])
        assert call.call_args.kwargs["num_predict"] == 1536
        assert [x["kind"] for x in result] == ["episode", "fact", "fact"]
        assert result[-1]["relation"] == "plan" and result[-1]["value"] == t["text"]
        assert all("modality" not in x for x in result)


def test_stages(monkeypatch):
    monkeypatch.setenv("EXTRACTION_MODE", "two_stage")
    t = turn("I ran in Rome.")
    prop = dict(
        statement="Alex ran in Rome",
        subject="Alex",
        quote=t["text"],
        location="Rome",
        time_text="",
        modality="completed_event",
    )
    with patch.object(
        model,
        "call",
        side_effect=[
            dict(propositions=[prop]),
            dict(records=[rec(t, index=0, location="Paris")]),
        ],
    ):
        assert model.extract(t, [])[0]["location"] == "Rome"
    with patch.object(
        model,
        "call",
        return_value=dict(
            propositions=[dict(prop, modality="speculation_or_reaction")]
        ),
    ) as c:
        assert model.extract(t, []) == [] and c.call_count == 1


def test_span():
    assert (
        span("I went to school", "Hi! I went, despite the rain, to school.")
        == "I went, despite the rain, to school."
    )
    assert mentioned("Sara", ["Sara’s book"]) and mentioned("dog", ["dogs"])
    assert not mentioned("Sara", ["Sarah"])


def test_person():
    t = turn("Your sister went to school.")
    assert rejection(rec(t), t) == "second_person_subject"


def test_merge():
    t = turn("I ran yesterday and today.")
    r = rec(t, "ran", "race", kind="episode", time_text="today")
    assert (
        len(
            personal.merge(
                [r, dict(r), dict(r, time_text="yesterday"), dict(r, location="Paris")]
            )
        )
        == 3
    )


@pytest.mark.parametrize(
    "time",
    [
        "in May",
        "May 2023",
        "two weeks ago",
        "a few days ago",
        "last summer",
        "next week",
        "every day",
        "daily",
        "every week",
        "weekly",
    ],
)
def test_times(time):
    assert time_of("I run " + time, "2023-06-02")[0] == time


def test_places():
    t = turn("I ran in the park every day.")
    r = rec(t, "ran", "race", kind="episode", time_text="Every day")
    assert (
        rejection(r, t) is None
        and r["location"] == "park"
        and r["time_text"] == "every day"
    )


def test_admission():
    m = Memory(":memory:", "qwen")
    t = turn("You visited Spain.")
    lock = Lock()

    def fake(*args):
        assert not lock.locked()
        return [rec(t)]

    with patch.object(model, "extract", fake), patch.object(
        personal, "checked_model", wraps=personal.checked_model
    ) as check, patch(
        "{}.store.checked_model".format(__package__), side_effect=AssertionError
    ):
        assert m.ingest_turn("s", t, lock=lock)["state"] == "rejected"
        assert check.call_count == 1
        assert "second_person_subject" in m.rows("s", "turns")[0]["error"]
    m.close()


def test_scope(tmp_path):
    rows = [
        dict(scope_id=s, turn=turn("I love art.", s), error="timeout")
        for s in ["A", "B"]
    ]
    (tmp_path / "model.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    with patch.object(model_test, "extract", return_value=[]), patch.object(
        model_test, "answer", return_value={}
    ):
        model_test.main(tmp_path)
    retried = [
        r
        for r in map(
            json.loads, (tmp_path / "model_writes.jsonl").read_text().splitlines()
        )
        if r.get("retry")
    ]
    assert [(r["scope_id"], r["state"]) for r in retried] == [
        ("A", "empty"),
        ("B", "empty"),
    ]


def test_wrong_clause():
    t = turn("Yeah, it's tough. I go running each day.")
    r = rec(t, "activity", "running", quote="Yeah, it's tough.")
    assert (
        rejection(r, t) is None
        and r["quote"] == "I go running each day."
        and r["time_text"] == "each day"
    )


@pytest.mark.parametrize(
    "line,relation",
    [
        ("I am researching colleges.", "status"),
        ("I could study abroad.", "plan"),
        ("It'll be hard as a teacher.", "plan"),
    ],
)
def test_future(line, relation):
    t = turn(line)
    r = rec(t, "status" if line.startswith("It") else "hobby", "study")
    assert rejection(r, t) is None and r["kind"] == "fact" and r["relation"] == relation


def test_subject_and_polarity():
    t = turn("She is five.")
    assert rejection(rec(t, "age", "five"), t) == "third_person_subject"
    t = turn("I don't like dogs, that's why I have cats.")
    r = rec(t, "likes", "cats")
    assert rejection(r, t) is None and r["value"] == "dogs" and r["negative"]
    t = turn("I love bowling!")
    r = rec(t, "likes", "bowling", negative=True)
    assert rejection(r, t) is None and not r["negative"]
