import json
from unittest.mock import patch
import pytest
from . import model, personal
from .adapter import online
from .store import Memory
from .extract import validate, checked_model, record, normalize_relation


def turn(s, name="Alex", d="D1"):
    return online("s", d, name, "2023-05-08T11:00:00", s)


def rec(t, rel="likes", v="art", **kw):
    r = record(t, "fact", t["speaker_id"], rel, v, t["text"])
    r.update(kw)
    return r


def test_payload():
    t = turn("I love art.")
    with patch.object(model.requests, "post") as p:
        p.return_value.json.return_value = dict(
            done_reason="stop",
            message=dict(
                content=json.dumps(
                    dict(records=[rec(t, source="fake", modality="current_fact")])
                )
            ),
        )
        assert (
            model.extract(t, [turn(f"prior{i}") for i in range(13)])[0]["source"]
            == "D1"
        )
        payload = p.call_args.kwargs["json"]
        msg = payload["messages"][-1]["content"]
        assert (
            "prior2" not in msg
            and "prior3" in msg
            and msg.endswith("Alex: I love art.")
        )
        array = payload["format"]["properties"]["records"]
        assert "source" not in array["items"]["properties"] and array["maxItems"] == 8
        assert payload["options"]["num_predict"] == 768 and not payload["think"]
        p.return_value.json.return_value = {"done_reason": "length"}
        with pytest.raises(ValueError, match="length"):
            model.extract(t, [])


def test_atomic():
    t = turn("Yesterday my daughter Ada and I skated and danced in Rome.")
    records = [
        rec(t, "daughter", "Ada"),
        rec(t, "skated", "ice", kind="episode"),
        rec(t, "danced", "tango", kind="episode"),
        rec(t, "skated", "ice", kind="episode", participants=["Ada"], location="Rome"),
    ]
    with patch.object(model, "extract", return_value=records):
        out = personal.extract(t, [])
    assert [r["relation"] for r in out] == ["child", "skated", "danced"]
    assert (
        out[1]["participants"] == ["Ada"] and out[1]["time_text"].lower() == "yesterday"
    )
    assert out[1]["location"] == "Rome"


def test_history(tmp_path):
    a = turn("My sister Nina works with Jim in Paris.")
    b = turn("She is a nurse there.", "Alex", "D2")
    r = rec(
        b,
        "job",
        "nurse",
        subject="Nina",
        participants=["Jim", "Ghost"],
        location="Paris",
    )
    m = Memory(tmp_path / "db", extractor="qwen")
    with patch.object(model, "extract", side_effect=[[], [r]]):
        m.ingest_turn("scope", a)
        res = m.ingest_turn("scope", b)
    assert res["state"] == "accepted"
    saved = res["records"][0]
    assert saved["participants"] == ["Jim"] and saved["location"] == "Paris"
    assert saved["relation"] == "occupation" and saved["op"] == "pending"
    assert checked_model([dict(r)], b, [a] + [turn("ok")] * 10) == []
    m.close()


@pytest.mark.parametrize(
    "rel,out,neg",
    [
        ("wife", "spouse", False),
        ("parent", "parent", False),
        ("dislike", "likes", True),
        ("讨厌", "likes", True),
        ("work as", "occupation", False),
        ("has_kids", "child", False),
        ("moved to", "live in", False),
        ("employed at", "work at", False),
    ],
)
def test_relations(rel, out, neg):
    assert normalize_relation(rel) == (out, neg)
    assert normalize_relation("moved to", False, "episode")[0] == "moved to"


@pytest.mark.parametrize(
    "s",
    [
        "I don't know what else to try.",
        "我没什么忌口",
        "I no longer drink milk.",
        "I know where she lives.",
        "I play clarinet. What about you?",
        "我没想过怎么做",
        "不吃辣吧",
    ],
)
def test_statement(s):
    t = turn(s)
    with patch.object(
        model, "extract", return_value=[rec(t, "status", "test", negative=True)]
    ) as fn:
        assert personal.extract(t, [])[0]["negative"]
        fn.assert_called_once()


@pytest.mark.parametrize(
    "s",
    [
        "",
        "你好！",
        "Sounds good!",
        "Where did you go? What did you eat?",
        "谢谢，你去哪儿了？",
        "推荐喝什么？",
        "今天别推荐咖啡。",
        "解除咖啡限制。",
    ],
)
def test_skip(s):
    with patch.object(model, "extract") as f:
        assert personal.extract(turn(s), []) == []
        f.assert_not_called()


def test_grounding():
    t = turn("I don’t like  spicy food! Do you?")
    a = turn("Anna likes tea.")
    good = rec(
        t,
        "dislike",
        "spicy food",
        quote="i don't like spicy food.",
        subject="me",
        location="Venus",
        participants=["Ann", "Anna"],
    )
    records = [
        good,
        rec(t, quote=a["text"]),
        rec(t, subject="Ghost"),
        rec(t, quote="Do you?"),
        rec(t, source="bad"),
        rec(t, negative=0),
    ]
    assert checked_model(records, t, [a]) == [good]
    assert good["quote"] in t["text"] and good["subject"] == "Alex"
    assert (
        good["negative"] and good["participants"] == ["Anna"] and not good["location"]
    )
    assert validate(good, t, [a])
    assert validate(rec(t), t)


def test_recovery():
    t = turn("我住在上海，我喜欢摄影。")
    with patch.object(model, "extract", side_effect=TimeoutError()):
        log = {}
        assert len(personal.extract(t, [], audit=log)) == 2 and "fallback" in log
    with patch.object(model, "extract", return_value=[]):
        assert personal.extract(t, []) == []


def test_update():
    t = turn("I love coffee.")
    with patch.object(
        model, "extract", return_value=[rec(t, "love", "coffee", participants=["Alex"])]
    ) as f:
        out = personal.extract(t, [])
        f.assert_called_once()
        assert len(out) == 1 and out[0]["participants"] == ["Alex"]


def test_bilingual_merge(tmp_path):
    a = turn("我住在上海，我喜欢摄影。")
    b = turn("我现在搬到了杭州。", d="D2")
    c = turn("我不再喜欢摄影了。", d="D3")
    proposals = [
        [
            rec(a, "live_in", "上海", quote="我住在上海"),
            rec(a, "hobby", "摄影", quote="我喜欢摄影"),
        ],
        [rec(b, "lives_in", "Hangzhou")],
        [rec(c, "likes", "photography", negative=True)],
    ]
    m = Memory(tmp_path / "db", extractor="qwen")
    with patch.object(model, "extract", side_effect=proposals):
        for t in (a, b, c):
            assert m.ingest_turn("x", t)["state"] == "accepted"
    facts = {
        (r["relation"], r["object"], r["polarity"], r["status"])
        for r in m.rows("x", "facts")
    }
    assert ("live in", "place:上海", 1, "historical") in facts
    assert ("live in", "place:杭州", 1, "current") in facts
    assert ("likes", "item:摄影", 0, "current") in facts
    m.close()


def test_plan_and_date():
    t = turn("We're thinking about going camping next month.")
    r = rec(t, "camping", "next month", kind="episode")
    assert validate(r, t) and r["relation"] == "plan" and r["kind"] == "fact"
    t = turn("Yesterday I ran a race.")
    r = rec(t, "ran", "race", kind="episode", quote="I ran a race")
    assert validate(r, t) and r["time_text"] == "yesterday"


def test_locative_and_vocative():
    t = turn("Thanks, Mia! I took this picture in Spain.")
    r = rec(
        t,
        "photographed",
        "Spain",
        kind="episode",
        quote="I took this picture in Spain.",
        participants=["Mia", "us"],
    )
    assert validate(r, t)
    assert r["location"] == "Spain" and not r["participants"]
